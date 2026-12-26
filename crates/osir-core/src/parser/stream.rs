//! Streams lower to ordinary, checked Core. Only the producer is user code.
//! At most one write is in flight, even when the producer cancels the stream.
use super::*;
use std::collections::HashSet;

#[derive(Clone, Copy)]
pub(super) struct Stream {
    block: u64,
    overlap: bool,
    read: bool,
}

impl Parser {
    pub(super) fn stream_schedule(&mut self, name: String) -> Result<(), ParseError> {
        if self.recipes.schedules.contains_key(&name) {
            return Err(self.err("duplicate schedule"));
        }
        let (mut block, mut input, mut output, mut pipe, mut read) =
            (0, false, false, false, false);
        while self.cur().kind != TokKind::RBrace {
            let option = self.expect_ident()?.0;
            self.expect(TokKind::LParen)?;
            match option.as_str() {
                "stream" if block == 0 => {
                    self.expect_kw("input")?;
                    self.expect(TokKind::Comma)?;
                    block = self.expect_uint()?;
                    if !(1..=128 * 1024 * 1024).contains(&block) {
                        return Err(self.err("stream block must be between 1 byte and 128 MiB"));
                    }
                }
                "double_buffer" => match self.expect_ident()?.0.as_str() {
                    "input" if !input => input = true,
                    "output" if !output => output = true,
                    _ => return Err(self.err("expected a distinct input or output buffer")),
                },
                "pipeline" if !pipe => {
                    if self.is_kw("read") {
                        self.bump();
                        self.expect(TokKind::Comma)?;
                        read = true;
                    }
                    self.expect_kw("compute")?;
                    self.expect(TokKind::Comma)?;
                    self.expect_kw("write")?;
                    pipe = true;
                }
                _ => {
                    return Err(
                        self.err(format!("duplicate or incompatible stream option {option}"))
                    );
                }
            }
            self.expect(TokKind::RParen)?;
        }
        self.bump();
        if block == 0 || output != pipe || input != read {
            return Err(self.err("expected stream(input,N) and double_buffer for each asynchronous pipeline endpoint"));
        }
        self.recipes.streams.insert(
            name,
            Stream {
                block,
                overlap: pipe,
                read,
            },
        );
        Ok(())
    }

    // Speculation is confined to a private, zero-initialized output. A world
    // token may retire local scratch, but must never trigger external work.
    fn stream_producer(&self, producer: &str) -> Result<usize, ParseError> {
        let f = self
            .module
            .find_function(producer)
            .ok_or_else(|| self.err("expected a previous stream producer"))?;
        let args = f
            .params
            .len()
            .checked_sub(5)
            .filter(|n| *n <= 16)
            .ok_or_else(|| {
                self.err("expected input, output, up to 16 u64 parameters and three tokens")
            })?;
        if f.region_params.len() != 2
            || f.returns.len() != 4
            || f.returns[0].1 != TypeExpr::u64_wrap()
            || f.params[2..2 + args]
                .iter()
                .any(|(_, ty)| *ty != TypeExpr::u64_wrap())
        {
            return Err(self.err("expected a stream producer with two region parameters, u64 arguments and a u64 length followed by three tokens"));
        }
        let mut todo = vec![f.body];
        let mut seen = HashSet::new();
        while let Some(region) = todo.pop() {
            if !seen.insert(region) {
                continue;
            }
            for &id in &self.module.region(region).nodes {
                let kind = &self.module.node(id).kind;
                match kind {
                    NodeKind::Io { .. }
                    | NodeKind::Variant { .. }
                    | NodeKind::ForeignCall { .. }
                    | NodeKind::AtomicRmw { .. }
                    | NodeKind::AtomicCas { .. } => {
                        return Err(self.err("stream producer has external effects"));
                    }
                    NodeKind::Call { callee, .. } => {
                        let called = self.module.find_function(callee).ok_or_else(|| {
                            self.err("stream requires previously defined callees")
                        })?;
                        todo.push(called.body);
                    }
                    _ => {}
                }
                todo.extend(crate::facts::child_regions(kind));
            }
        }
        Ok(args)
    }

    pub(super) fn stream_pipeline(
        &mut self,
        name: &str,
        span: Span,
        policy: Stream,
    ) -> Result<(), ParseError> {
        self.expect_kw("using")?;
        self.expect_ident()?;
        self.expect(TokKind::Eq)?;
        let pipe = self.is_kw("read_stream");
        let file = pipe || self.is_kw("read_blocks");
        if policy.overlap && policy.read != file {
            return Err(self.err("read_blocks or read_stream requires pipeline(read,compute,write), write_blocks requires pipeline(compute,write)"));
        }
        self.expect_kw(if pipe {
            "read_stream"
        } else if file {
            "read_blocks"
        } else {
            "write_blocks"
        })?;
        self.expect(TokKind::LParen)?;
        let producer = self.expect_ident()?.0;
        self.expect(TokKind::Comma)?;
        let extra = self.expect_uint()?;
        self.expect(TokKind::RParen)?;
        let block = policy.block;
        if extra > 128 * 1024 * 1024 - block {
            return Err(self.err("stream output capacity exceeds 128 MiB"));
        }
        let count = self.stream_producer(&producer)?;
        let params: String = (0..count).map(|i| format!("arg{i}: u64<wrap>, ")).collect();
        let args: String = (0..count).map(|i| format!("arg{i}, ")).collect();
        let buffers = if policy.overlap { 2 } else { 1 };
        let (body, mode) = match (file, policy.overlap) {
            (false, false) => (include_str!("stream_serial.inc").to_string(), "sequential"),
            (false, true) => (
                include_str!("stream_async.inc").to_string(),
                "double_buffer(output) pipeline(compute,write)",
            ),
            (true, false) if pipe => (
                include_str!("stream_pipe.inc")
                    .replace("@body", include_str!("stream_pipe_serial.inc")),
                "sequential read_stream",
            ),
            (true, false) => (
                include_str!("stream_file.inc")
                    .replace("@body", include_str!("stream_read_serial.inc")),
                "sequential read",
            ),
            (true, true) => {
                let (wrapper, step, init, more, world) = if pipe {
                    (
                        include_str!("stream_pipe.inc"),
                        include_str!("stream_pipe_step.inc"),
                        "%runa = u32.eq(%ea, 0:u32<wrap>)",
                        "bool.and(%runend, true)",
                        "w",
                    )
                } else {
                    (
                        include_str!("stream_file.inc"),
                        include_str!("stream_read_step.inc"),
                        "",
                        "u64.lt(%offend, %n)",
                        "%ws",
                    )
                };
                let steps = include_str!("stream_read_async.inc")
                    .replace("@init", init)
                    .replace("@more", more)
                    .replace("@world", world)
                    .replace("@step_a", &read_step(step, true))
                    .replace("@step_b", &read_step(step, false));
                (
                    wrapper.replace("@body", &steps),
                    "double_buffer(input) double_buffer(output) pipeline(read,compute,write)",
                )
            }
        };
        let code = [include_str!("stream_chunk.inc"), &body]
            .concat()
            .replace("@access", if file { "mut" } else { "shr" })
            .replace("@skip", if file { "0:u64<wrap>" } else { "off" })
            .replace("@name", name)
            .replace("@producer", &producer)
            .replace("@block", &block.to_string())
            .replace("@extra", &extra.to_string())
            .replace("@reuse", &(buffers * block).to_string())
            .replace("@params", &params)
            .replace("@args", &args);
        let source = if pipe { "read_stream until EOF, " } else { "" };
        self.module.row_demand.push(format!(
            "{name}: stream(input,{block}) {mode}, {source}producer {producer}, output <= {} bytes, input scratch <= {} bytes, ordered, stop on first error",
            buffers * (block + extra), if file { buffers * block } else { 0 }
        ));
        self.expand_functions(&code, span)
    }
}

// Unroll the two halves of one iteration so each pending token has a
// statically known buffer. In the second half we consume the first half's
// tickets; the loop back-edge carries the new ones.
fn read_step(step: &str, first: bool) -> String {
    let (here, other, next) = if first {
        ("a", "b", "b")
    } else {
        ("b", "a", "end")
    };
    step.replace("@input", if first { "%ixb" } else { "%freea" })
        .replace("@output", if first { "%oya" } else { "%outb" })
        .replace("@ticket", if first { "%whb" } else { "%ticketa" })
        .replace("@pending", if first { "%pwb" } else { "%pendinga" })
        .replace("@next", next)
        .replace("@i", here)
        .replace("@j", other)
        .replace("@I", &here.to_uppercase())
        .replace("@J", &other.to_uppercase())
}
