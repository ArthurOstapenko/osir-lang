; Positional input, ordered output. Descriptors are borrowed, not closed.
fn @name(src: i32<wrap>, fd: i32<wrap>, @params w: st<world>)
    -> (error: u32<wrap>, w': st<world>)
{
  (%n, %es, %ws) = io.size(src, w)
  %known = u32.eq(%es, 0:u32<wrap>)
  %distinct = i32.ne(src, fd)
  %valid = bool.and(%known, %distinct)
  %nonempty = u64.gt(%n, 0:u64<wrap>)
  %run = bool.and(%valid, %nonempty)
  (%result, %wf) = gamma(%run, then = {
    %first = u64.min(%n, @block:u64<wrap>)
    %ca = u64.add<wrap>(%first, @extra:u64<wrap>)
    (%xa, %sxa) = region.alloc<IA>(%first, u8<wrap>)
    (%ya, %sya) = region.alloc<OA>(%ca, u8<wrap>)
    @body
  }, else = {
    %status = select(%distinct, %es, 1:u32<wrap>)
    yield (%status, %ws)
  })
  return (%result, %wf)
}
