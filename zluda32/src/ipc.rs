use cuda_types::cuda::CUerror;
use rkyv::rancor::{Failure, Strategy};
use rkyv::{Archive, Deserialize, Portable, Serialize};
use std::env;
use std::num::NonZeroU32;
use std::os::windows::io::{AsHandle, AsRawHandle};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use windows::core::Error;
use windows::Win32::Foundation::*;
use windows::Win32::System::Threading::*;
use zluda_server_common::{Opcode, Serializer};

/// How long to wait for a reply before also checking if the server still runs
const REPLY_FAST_PATH_MS: u32 = 100;

pub(crate) struct Server {
    local: zluda_server_common::Endpoint,
    remote: zluda_server_common::Endpoint,
    child: Child,
    // The server exited or can't be reached, there will be no more replies
    lost: bool,
    arena: stumpalo::Arena,
}

impl Server {
    pub unsafe fn start() -> Result<Self, Error> {
        let local = zluda_server_common::Endpoint::new()?;
        let remote = zluda_server_common::Endpoint::new()?;
        let spawn_server = |path: &PathBuf| {
            Command::new(path)
                .args([
                    &local.event_name,
                    &local.shared_memory.name,
                    &remote.event_name,
                    &remote.shared_memory.name,
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .current_dir(path.parent().unwrap())
                .spawn()
        };
        let mut primary_path = zluda_common::os::self_path().ok_or(Error::new(
            E_FAIL,
            "Could not get path to the executing module",
        ))?;
        primary_path.pop();
        if cfg!(debug_assertions) {
            primary_path.push("../../debug/zluda64_server.exe");
        } else {
            primary_path.push("../zluda64_server.exe");
        };
        let fallback_path = env::var("ZLUDA64_PATH").ok().map(PathBuf::from);
        let child = match (spawn_server(&primary_path), fallback_path) {
            (Ok(c), _) => c,
            (Err(_), Some(mut fallback_path)) => {
                fallback_path.push("zluda64_server.exe");
                spawn_server(&fallback_path)?
            }
            (Err(e), None) => return Err(e.into()),
        };
        zluda_windows::kill_child_on_process_exit(HANDLE(child.as_handle().as_raw_handle()))?;
        wait_for_reply(*local.event, process_handle(&child))?;
        read_git_version(&local)?;
        let arena = stumpalo::Arena::new();
        Ok(Server {
            local,
            remote,
            child,
            lost: false,
            arena,
        })
    }

    /// Passes the request in the shared memory to the server and waits for the reply.
    /// Fails if the server exits without replying
    fn call(&mut self) -> Result<(), CUerror> {
        if self.lost {
            return Err(CUerror::UNKNOWN);
        }
        let result = signal_and_wait_for_reply(
            *self.remote.event,
            *self.local.event,
            process_handle(&self.child),
        );
        result.map_err(|_| {
            self.lost = true;
            CUerror::UNKNOWN
        })
    }

    pub(crate) fn remote_call_zero_copy<Out: Portable + Clone>(
        &mut self,
        opcode: Opcode,
        data: impl for<'a, 'b> Serialize<Serializer<'a, 'b>>,
    ) -> Result<Out, CUerror> {
        self.remote.shared_memory.write_header(opcode as u32);
        self.remote.shared_memory.write_body(&data);
        self.call()?;
        let return_value = self.local.shared_memory.read_header();
        match NonZeroU32::new(return_value) {
            None => Ok(()),
            Some(code) => Err(CUerror(code)),
        }?;
        Ok(self.local.shared_memory.read_body())
    }

    pub(crate) fn remote_call_framed_in<Out: Portable + Clone>(
        &mut self,
        opcode: Opcode,
        data: impl for<'a, 'b> Serialize<Serializer<'a, 'b>>,
    ) -> Result<Out, CUerror> {
        let opcode = opcode as u32;
        self.remote.shared_memory.write_header(opcode);
        let old_shmem = self
            .remote
            .shared_memory
            .serialize_body(&mut self.arena, &data)?;
        if let Some(mut old_shmem) = old_shmem {
            self.remote.shared_memory.write_header(opcode);
            old_shmem.write_header(u32::MAX);
            old_shmem.write_buffer(self.remote.shared_memory.name.as_bytes());
        }
        self.call()?;
        let return_value = self.local.shared_memory.read_header();
        match NonZeroU32::new(return_value) {
            None => Ok(()),
            Some(code) => Err(CUerror(code)),
        }?;
        Ok(self.local.shared_memory.read_body())
    }

    pub(crate) fn remote_call_framed_out<Out: Archive>(
        &mut self,
        opcode: Opcode,
        data: impl for<'a, 'b> Serialize<Serializer<'a, 'b>>,
    ) -> Result<Out, CUerror>
    where
        <Out as Archive>::Archived: Deserialize<Out, Strategy<(), Failure>>,
    {
        self.remote.shared_memory.write_header(opcode as u32);
        self.remote.shared_memory.write_body(&data);
        self.call()?;
        let mut return_value = self.local.shared_memory.read_header();
        if return_value == u32::MAX {
            let new_shmem_name = unsafe {
                String::from_utf8_unchecked(self.local.shared_memory.read_buffer().to_vec())
            };
            let new_shmem =
                unsafe { zluda_server_common::SharedMemory::open(new_shmem_name, None) }
                    .map_err(|_| CUerror::MAP_FAILED)?;
            self.local.shared_memory = new_shmem;
            return_value = self.local.shared_memory.read_header();
        }
        match NonZeroU32::new(return_value) {
            None => Ok(()),
            Some(code) => Err(CUerror(code)),
        }?;
        self.local.shared_memory.deserialize_body()
    }
}

fn process_handle(child: &Child) -> HANDLE {
    HANDLE(child.as_raw_handle())
}

/// The common case, a quick reply, takes a single system call. Only when there is
/// no reply for a while do we start watching the server process, too
fn signal_and_wait_for_reply(request: HANDLE, reply: HANDLE, server: HANDLE) -> Result<(), Error> {
    match unsafe { SignalObjectAndWait(request, reply, REPLY_FAST_PATH_MS, false) } {
        WAIT_OBJECT_0 => Ok(()),
        WAIT_TIMEOUT => wait_for_reply(reply, server),
        _ => Err(Error::from_thread()),
    }
}

fn wait_for_reply(reply: HANDLE, server: HANDLE) -> Result<(), Error> {
    // If both are signaled this returns the first one: a reply sent just before
    // the server exited still counts
    match unsafe { WaitForMultipleObjects(&[reply, server], false, INFINITE) } {
        WAIT_OBJECT_0 => Ok(()),
        WAIT_FAILED => Err(Error::from_thread()),
        _ => Err(Error::new(E_FAIL, "zluda64_server exited unexpectedly")),
    }
}

fn read_git_version(local: &zluda_server_common::Endpoint) -> Result<(), Error> {
    let opcode = local.shared_memory.read_header();
    if opcode != Opcode::Startup as u32 {
        return Err(Error::empty());
    }
    let git_sha = env!("VERGEN_GIT_SHA");
    let git_version = local.shared_memory.read_buffer();
    if git_version != git_sha.as_bytes() {
        return Err(Error::new(
            E_FAIL,
            "Git version mismatch between zluda and zluda64_server",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;
    use windows::core::Owned;

    fn event() -> Owned<HANDLE> {
        unsafe { Owned::new(CreateEventA(None, false, false, None).unwrap()) }
    }

    fn running_process() -> Child {
        // Waits for input that never comes
        Command::new("cmd.exe")
            .arg("/c")
            .arg("pause")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .unwrap()
    }

    fn exited_process() -> Child {
        let mut child = Command::new("cmd.exe")
            .args(["/c", "exit"])
            .spawn()
            .unwrap();
        child.wait().unwrap();
        child
    }

    #[test]
    fn returns_quick_reply() {
        let (request, reply) = (event(), event());
        let mut server = running_process();
        unsafe { SetEvent(*reply) }.unwrap();
        assert!(signal_and_wait_for_reply(*request, *reply, process_handle(&server)).is_ok());
        // The request was signaled
        assert_eq!(unsafe { WaitForSingleObject(*request, 0) }, WAIT_OBJECT_0);
        server.kill().unwrap();
    }

    #[test]
    fn returns_reply_slower_than_the_fast_path() {
        let (request, reply) = (event(), event());
        let mut server = running_process();
        let reply_address = reply.0 as usize;
        let replier = thread::spawn(move || {
            thread::sleep(Duration::from_millis(3 * REPLY_FAST_PATH_MS as u64));
            unsafe { SetEvent(HANDLE(reply_address as _)) }.unwrap();
        });
        assert!(signal_and_wait_for_reply(*request, *reply, process_handle(&server)).is_ok());
        replier.join().unwrap();
        server.kill().unwrap();
    }

    #[test]
    fn fails_if_server_exits_during_call() {
        let (request, reply) = (event(), event());
        let mut server = running_process();
        let server_handle = server.as_handle().try_clone_to_owned().unwrap();
        let killer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(3 * REPLY_FAST_PATH_MS as u64));
            server.kill().unwrap();
        });
        let server_handle_raw = HANDLE(server_handle.as_raw_handle());
        assert!(signal_and_wait_for_reply(*request, *reply, server_handle_raw).is_err());
        killer.join().unwrap();
    }

    #[test]
    fn reply_sent_before_server_exit_counts() {
        let reply = event();
        let server = exited_process();
        unsafe { SetEvent(*reply) }.unwrap();
        assert!(wait_for_reply(*reply, process_handle(&server)).is_ok());
        assert!(wait_for_reply(*reply, process_handle(&server)).is_err());
    }
}
