; Unknown length. Input belongs exclusively to this operation until EOF or error.
fn @name(src: i32<wrap>, fd: i32<wrap>, @params w: st<world>)
    -> (error: u32<wrap>, w': st<world>)
{
  %distinct = i32.ne(src, fd)
  (%result, %wf) = gamma(%distinct, then = {
    %n = u64.add<wrap>(9223372036854775807:u64<wrap>, 0:u64<wrap>)
    %first = u64.add<wrap>(@block:u64<wrap>, 0:u64<wrap>)
    %ca = u64.add<wrap>(%first, @extra:u64<wrap>)
    (%xa, %sxa) = region.alloc<IA>(%first, u8<wrap>)
    (%ya, %sya) = region.alloc<OA>(%ca, u8<wrap>)
    @body
  }, else = { yield (1:u32<wrap>, w) })
  return (%result, %wf)
}
