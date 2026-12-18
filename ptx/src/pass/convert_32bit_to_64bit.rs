// This pass modifies 32 bit module to run on 64 bit implementation
// It extracts each global variable (except `.shared`) and then goes through
// every global and:
// * If it's a global variable it gets erased
// * If it's a kernel:
//   * We injects new arguments
//      * 64 bit pointer to the global memory
//      * For each global variable, a 32 bit pseudo-pointer
// A later pass will transform all loads from 32 bit pseudo-pointers into loads
// from the 64 bit pointer with an offset

use crate::{
    pass::{
        error_todo, error_unreachable, Directive2, Function, Function32,
        GlobalStringIdentResolver2, SpirvWord, Statement,
    },
    TranslateError,
};
use kernel_metadata::{Global32Bit, ModuleMetadata32Bit};
use ptx_parser::{self as ast, LdDetails, RegOrImmediate, Variable};
use rustc_hash::FxHashMap;

pub(super) fn run<'input>(
    resolver: &mut GlobalStringIdentResolver2<'input>,
    directives: Vec<Directive2<ast::Instruction<SpirvWord>, SpirvWord>>,
) -> Result<
    (
        Vec<Directive2<ast::Instruction<SpirvWord>, SpirvWord>>,
        ModuleMetadata32Bit,
    ),
    TranslateError,
> {
    let (global_ids, globals) = collect_globals(resolver, &directives)?;
    let mut explicit_args_size_align = Vec::new();
    let directives = directives
        .into_iter()
        .filter_map(|directive| {
            run_directive(
                resolver,
                directive,
                &global_ids,
                &mut explicit_args_size_align,
            )
            .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((
        directives,
        ModuleMetadata32Bit {
            globals,
            explicit_args_size_align,
        },
    ))
}

pub(super) fn collect_globals<'a, 'input>(
    resolver: &mut GlobalStringIdentResolver2<'input>,
    directives: &[Directive2<ast::Instruction<SpirvWord>, SpirvWord>],
) -> Result<(Vec<SpirvWord>, Vec<Global32Bit>), TranslateError> {
    let (ids, globals): (Vec<SpirvWord>, Vec<Global32Bit>) = directives
        .iter()
        .filter_map(|directive| match directive {
            Directive2::Variable(_, var) if pass_through_variable(var) => None,
            Directive2::Variable(_, var)
                if matches!(
                    var.info.state_space,
                    ast::StateSpace::Const | ast::StateSpace::Global
                ) =>
            {
                Some(get_global_details(resolver, var))
            }
            Directive2::Method(..) => None,
            _ => Some(Err(error_todo())),
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    Ok((ids, globals))
}

fn pass_through_variable(variable: &Variable<SpirvWord>) -> bool {
    matches!(variable.info.state_space, ast::StateSpace::Shared)
        || matches!(variable.info.v_type, ast::Type::Texref | ast::Type::Surfref)
}

fn get_global_details<'input>(
    resolver: &mut GlobalStringIdentResolver2<'input>,
    variable: &Variable<SpirvWord>,
) -> Result<(SpirvWord, Global32Bit), TranslateError> {
    let entry = resolver
        .ident_map
        .get(&variable.name)
        .ok_or_else(error_unreachable)?;
    let text_name = entry
        .name
        .as_ref()
        .ok_or_else(error_unreachable)?
        .to_string();
    let layout = variable.info.v_type.layout().ok_or_else(error_todo)?;
    Ok((
        variable.name,
        Global32Bit {
            name: text_name,
            align: variable.info.align.unwrap_or(layout.align() as u32),
            initializer: get_initializer_bytes(&variable.info, layout.size())?,
        },
    ))
}

// Returns content of the variable as it should be laid out in the GPU memory
fn get_initializer_bytes(
    info: &ast::VariableInfo<SpirvWord>,
    size: usize,
) -> Result<Vec<u8>, TranslateError> {
    let scalar_type = match info.v_type {
        ast::Type::Scalar(type_) | ast::Type::Vector(_, type_) | ast::Type::Array(_, type_, _) => {
            type_
        }
        ast::Type::Texref | ast::Type::Surfref => return Err(error_unreachable()),
    };
    let mut result = Vec::with_capacity(size);
    for value in info.array_init.iter() {
        match value {
            RegOrImmediate::Imm(value) => append_immediate(&mut result, scalar_type, *value)?,
            // Address of another global, it's not known until the module is loaded
            RegOrImmediate::Reg(_) => return Err(error_todo()),
        }
    }
    if result.len() > size {
        return Err(error_unreachable());
    }
    // Parser does not support initializers for vectors and multi-dimensional
    // arrays. They are always zeroed and have fewer initial values than elements
    result.resize(size, 0);
    Ok(result)
}

fn append_immediate(
    result: &mut Vec<u8>,
    type_: ast::ScalarType,
    value: ast::ImmediateValue,
) -> Result<(), TranslateError> {
    use ast::{ImmediateValue, ScalarKind, ScalarType};
    let size = type_.size_of() as usize;
    let bits = match (type_, value) {
        (_, value) if value.get_bits() == 0 => 0,
        (ScalarType::F16, ImmediateValue::F32(x)) => half::f16::from_f32(x).to_bits() as u128,
        (ScalarType::F16, ImmediateValue::F64(x)) => half::f16::from_f64(x).to_bits() as u128,
        (ScalarType::F32, ImmediateValue::F64(x)) => (x as f32).to_bits() as u128,
        (ScalarType::F64, ImmediateValue::F32(x)) => (x as f64).to_bits() as u128,
        (ScalarType::F32 | ScalarType::B32, ImmediateValue::F32(x)) => x.to_bits() as u128,
        (ScalarType::F64 | ScalarType::B64, ImmediateValue::F64(x)) => x.to_bits() as u128,
        (_, ImmediateValue::U64(x)) if type_.kind() != ScalarKind::Float => x as u128,
        (_, ImmediateValue::S64(x)) if type_.kind() != ScalarKind::Float => x as i128 as u128,
        _ => return Err(error_todo()),
    };
    result.extend_from_slice(&bits.to_le_bytes()[..size]);
    Ok(())
}

fn run_directive<'input>(
    resolver: &mut GlobalStringIdentResolver2<'input>,
    directive: Directive2<ast::Instruction<SpirvWord>, SpirvWord>,
    globals_ids: &[SpirvWord],
    explicit_args_size_align: &mut Vec<(String, Vec<(u32, u32)>)>,
) -> Result<Option<Directive2<ast::Instruction<SpirvWord>, SpirvWord>>, TranslateError> {
    Ok(match directive {
        Directive2::Variable(linking, varinfo) if pass_through_variable(&varinfo) => {
            Some(Directive2::Variable(linking, varinfo))
        }
        Directive2::Method(method) => Some(Directive2::Method(run_method(
            resolver,
            method,
            globals_ids,
            explicit_args_size_align,
        )?)),
        _ => None,
    })
}

fn run_method<'input>(
    resolver: &mut GlobalStringIdentResolver2<'input>,
    mut method: Function<ast::Instruction<SpirvWord>, SpirvWord>,
    globals_ids: &[SpirvWord],
    explicit_args_size_align: &mut Vec<(String, Vec<(u32, u32)>)>,
) -> Result<Function<ast::Instruction<SpirvWord>, SpirvWord>, TranslateError> {
    let is_kernel = method.is_kernel();
    if let Some(ref mut body) = method.body {
        if !is_kernel {
            return Err(error_todo());
        }
        let mut result = Vec::with_capacity(body.len());
        let mut old_body = std::mem::take(body).into_iter().peekable();
        while let Some(Statement::Label(_)) = old_body.peek() {
            result.push(old_body.next().unwrap());
        }
        let text_name = method
            .import_as
            .as_deref()
            .or_else(|| {
                resolver
                    .ident_map
                    .get(&method.name)?
                    .name
                    .as_ref()
                    .map(|x| x.as_ref())
            })
            .ok_or_else(error_unreachable)?
            .to_string();
        let argument_sizes = method
            .input_arguments
            .iter()
            .map(|arg| {
                let layout = arg.info.v_type.layout().unwrap();
                let size = layout.size() as u32;
                // `.param .align 4 .b8 x[12]` is a byte array aligned to 4:
                // the explicit alignment places it in the parameter buffer
                let align = (layout.align() as u32).max(arg.info.align.unwrap_or(0));
                (size, align)
            })
            .collect();
        explicit_args_size_align.push((text_name, argument_sizes));
        let implicit_memory_ptr = add_hidden_argument(
            resolver,
            ast::ScalarType::B64,
            &mut method.input_arguments,
            &mut result,
        );
        let globals_remapping = globals_ids
            .iter()
            .map(|&id| {
                (
                    id,
                    add_hidden_argument(
                        resolver,
                        ast::ScalarType::B32,
                        &mut method.input_arguments,
                        &mut result,
                    ),
                )
            })
            .collect::<FxHashMap<_, _>>();
        for statement in old_body {
            run_statement(&mut result, &globals_remapping, statement)?;
        }
        *body = result;
        method.kernel_meta32 = Some(Function32 {
            implicit_memory_ptr,
        });
    }
    Ok(method)
}

fn run_statement<'input>(
    result: &mut Vec<Statement<ptx_parser::Instruction<SpirvWord>, SpirvWord>>,
    globals_remapping: &FxHashMap<SpirvWord, SpirvWord>,
    statement: Statement<ptx_parser::Instruction<SpirvWord>, SpirvWord>,
) -> Result<(), TranslateError> {
    let statement =
        statement.visit_map(&mut |mut arg: SpirvWord,
                                   _type_space: Option<(&ast::Type, ast::StateSpace)>,
                                   _is_dst: bool,
                                   _relaxed_type_check: bool| {
            if let Some(new_arg) = globals_remapping.get(&arg) {
                arg = *new_arg;
            }
            Ok(arg)
        })?;
    result.push(statement);
    Ok(())
}

fn add_hidden_argument<'input>(
    resolver: &mut GlobalStringIdentResolver2<'input>,
    type_: ast::ScalarType,
    input_arguments: &mut Vec<ast::Variable<SpirvWord>>,
    body: &mut Vec<Statement<ast::Instruction<SpirvWord>, SpirvWord>>,
) -> SpirvWord {
    let implicit_argument_param = resolver.register_unnamed(Some((
        ast::Type::Scalar(type_),
        ast::StateSpace::ParamEntry,
    )));
    input_arguments.push(ast::Variable {
        name: implicit_argument_param,
        info: ast::VariableInfo {
            align: None,
            v_type: ast::Type::Scalar(type_),
            state_space: ast::StateSpace::ParamEntry,
            array_init: Vec::new(),
        },
    });
    let implicit_argument =
        resolver.register_unnamed(Some((ast::Type::Scalar(type_), ast::StateSpace::Reg)));
    body.push(Statement::Instruction(ast::Instruction::Ld {
        data: LdDetails {
            qualifier: ast::LdStQualifier::Weak,
            state_space: ast::StateSpace::ParamEntry,
            caching: ast::LdCacheOperator::Cached,
            typ: ast::Type::Scalar(type_),
            non_coherent: false,
        },
        arguments: ast::LdArgs {
            dst: implicit_argument,
            src: implicit_argument_param,
        },
    }));
    implicit_argument
}
