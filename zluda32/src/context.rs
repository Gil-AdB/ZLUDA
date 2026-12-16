//! Bookkeeping for CUDA contexts.
//!
//! zluda64_server runs everything in a single context, so contexts exist only on
//! this side. We record what was created in each of them in order to release it
//! when the context gets destroyed.

use cuda_types::cuda::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::{cell::RefCell, ffi::c_void, ptr};

const NO_CONTEXT: CUcontext = CUcontext(ptr::null_mut());

/// Contexts made current on a thread, the last one is the current one
pub(crate) struct ContextStack(RefCell<Vec<(CUcontext, CUdevice)>>);

impl ContextStack {
    pub(crate) fn new() -> Self {
        ContextStack(RefCell::new(Vec::new()))
    }

    pub(crate) fn push(&self, ctx: CUcontext, dev: CUdevice) {
        self.0.borrow_mut().push((ctx, dev));
    }

    /// Replaces the current context, a null context pops it
    pub(crate) fn set_current(&self, ctx: CUcontext) {
        let mut stack = self.0.borrow_mut();
        stack.pop();
        if ctx != NO_CONTEXT {
            stack.push((ctx, 0));
        }
    }

    pub(crate) fn pop_if_current(&self, ctx: CUcontext) {
        let mut stack = self.0.borrow_mut();
        stack.pop_if(|(current, _)| *current == ctx);
    }

    pub(crate) fn unwrap(&self, ctx: CUcontext) -> Result<CUcontext, CUerror> {
        if ctx.0.is_null() {
            let stack = self.0.borrow();
            stack
                .last()
                .map(|(ctx, _)| *ctx)
                .ok_or(CUerror::INVALID_VALUE)
        } else {
            Ok(ctx)
        }
    }

    pub(crate) fn current(&self) -> (CUcontext, CUdevice) {
        self.0.borrow().last().copied().unwrap_or((NO_CONTEXT, 0))
    }
}

/// Something that lives until it's destroyed or its context is.
/// The order is the order of releasing
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Resource {
    Event(u32),
    Stream(u32),
    Module(u32),
    Memory(u32),
    HostMemory(usize),
}

pub(crate) type StorageDestructor = extern "system" fn(CUcontext, *mut c_void, *mut c_void);

#[derive(Default)]
pub(crate) struct Context {
    /// Context local storage: key -> (value, destructor)
    pub(crate) storage: FxHashMap<usize, (usize, Option<StorageDestructor>)>,
    resources: FxHashSet<Resource>,
}

pub(crate) struct Contexts {
    last: usize,
    live: FxHashMap<CUcontext, Context>,
    /// Resources created without a known context, these are never released for the user
    unowned: FxHashSet<Resource>,
}

impl Contexts {
    const FIRST: usize = 1024 * 1024 + 1;

    pub(crate) fn new() -> Self {
        Self {
            last: Self::FIRST - 1,
            live: FxHashMap::default(),
            unowned: FxHashSet::default(),
        }
    }

    pub(crate) fn create(&mut self) -> CUcontext {
        // Handles are not reused, it allows us to recognize destroyed contexts
        self.last += 1;
        let ctx = CUcontext(self.last as *mut _);
        self.live.insert(ctx, Context::default());
        ctx
    }

    pub(crate) fn get_mut(&mut self, ctx: CUcontext) -> Result<&mut Context, CUerror> {
        let error = self.missing_context_error(ctx);
        self.live.get_mut(&ctx).ok_or(error)
    }

    /// Returns everything that was still alive in the context, in the order of releasing
    pub(crate) fn remove(&mut self, ctx: CUcontext) -> Result<Vec<Resource>, CUerror> {
        let context = self
            .live
            .remove(&ctx)
            .ok_or_else(|| self.missing_context_error(ctx))?;
        let mut resources = context.resources.into_iter().collect::<Vec<_>>();
        resources.sort_unstable();
        Ok(resources)
    }

    fn missing_context_error(&self, ctx: CUcontext) -> CUerror {
        if ctx == NO_CONTEXT {
            CUerror::INVALID_VALUE
        } else if (Self::FIRST..=self.last).contains(&(ctx.0 as usize)) {
            CUerror::CONTEXT_IS_DESTROYED
        } else {
            CUerror::INVALID_CONTEXT
        }
    }

    /// Fails if new resources can't be created in the context.
    /// An absent context is an error in CUDA, but we have always allowed it
    pub(crate) fn check_usable(&self, ctx: CUcontext) -> Result<(), CUerror> {
        if self.live.contains_key(&ctx) {
            return Ok(());
        }
        match self.missing_context_error(ctx) {
            CUerror::CONTEXT_IS_DESTROYED => Err(CUerror::CONTEXT_IS_DESTROYED),
            _ => Ok(()),
        }
    }

    pub(crate) fn add_resource(&mut self, ctx: CUcontext, resource: Resource) {
        match self.live.get_mut(&ctx) {
            Some(context) => context.resources.insert(resource),
            None => self.unowned.insert(resource),
        };
    }

    /// Returns false if there's no such resource
    pub(crate) fn remove_resource(&mut self, resource: Resource) -> bool {
        // Doesn't have to be destroyed with its own context being current
        self.unowned.remove(&resource)
            || self
                .live
                .values_mut()
                .any(|context| context.resources.remove(&resource))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_current_replaces_top_of_stack() {
        let mut contexts = Contexts::new();
        let (a, b) = (contexts.create(), contexts.create());
        let stack = ContextStack::new();
        stack.push(a, 0);
        stack.push(b, 0);
        stack.set_current(a);
        assert_eq!(stack.current().0, a);
        stack.set_current(NO_CONTEXT);
        assert_eq!(stack.current().0, a);
        stack.set_current(b);
        stack.set_current(NO_CONTEXT);
        assert_eq!(stack.current().0, NO_CONTEXT);
        stack.set_current(NO_CONTEXT);
        assert_eq!(stack.current().0, NO_CONTEXT);
    }

    #[test]
    fn destroyed_context_is_popped_only_if_current() {
        let mut contexts = Contexts::new();
        let (a, b) = (contexts.create(), contexts.create());
        let stack = ContextStack::new();
        stack.push(a, 0);
        stack.push(b, 0);
        stack.pop_if_current(a);
        assert_eq!(stack.current().0, b);
        stack.pop_if_current(b);
        assert_eq!(stack.current().0, a);
    }

    #[test]
    fn remove_returns_only_own_resources_in_order() {
        let mut contexts = Contexts::new();
        let (a, b) = (contexts.create(), contexts.create());
        contexts.add_resource(a, Resource::Memory(1));
        contexts.add_resource(a, Resource::HostMemory(2));
        contexts.add_resource(a, Resource::Module(3));
        contexts.add_resource(a, Resource::Stream(4));
        contexts.add_resource(a, Resource::Event(5));
        contexts.add_resource(a, Resource::Memory(6));
        contexts.add_resource(b, Resource::Memory(7));
        contexts.add_resource(NO_CONTEXT, Resource::Memory(8));
        assert!(contexts.remove_resource(Resource::Memory(6)));
        assert!(!contexts.remove_resource(Resource::Memory(6)));
        assert_eq!(
            contexts.remove(a),
            Ok(vec![
                Resource::Event(5),
                Resource::Stream(4),
                Resource::Module(3),
                Resource::Memory(1),
                Resource::HostMemory(2),
            ])
        );
        assert!(!contexts.remove_resource(Resource::Memory(1)));
        assert!(contexts.remove_resource(Resource::Memory(8)));
        assert_eq!(contexts.remove(b), Ok(vec![Resource::Memory(7)]));
    }

    #[test]
    fn errors_match_nvidia_driver() {
        let mut contexts = Contexts::new();
        let a = contexts.create();
        assert_eq!(contexts.check_usable(a), Ok(()));
        assert_eq!(contexts.remove(a), Ok(vec![]));
        assert_eq!(contexts.remove(a), Err(CUerror::CONTEXT_IS_DESTROYED));
        assert_eq!(contexts.remove(NO_CONTEXT), Err(CUerror::INVALID_VALUE));
        assert_eq!(contexts.check_usable(a), Err(CUerror::CONTEXT_IS_DESTROYED));
        assert_ne!(contexts.create(), a);
    }
}
