fn @name<I>(x: slice<I, shr, u8<wrap>>, fd: i32<wrap>, @params sx: st<I>, w: st<world>)
    -> (error: u32<wrap>, sx': st<I>, w': st<world>)
{
  %n = slice.len(x)
  %first = u64.min(%n, @block:u64<wrap>)
  %full = u64.add<wrap>(%first, @extra:u64<wrap>)
  %empty = u64.eq(%n, 0:u64<wrap>)
  %cap = select(%empty, 0:u64<wrap>, %full)
  (%y, %sy) = region.alloc<Y>(%cap, u8<wrap>)
  (%err, %sx9, %sy9, %w9) = theta_while(max = %n, init = (0:u32<wrap>, sx, %sy, w)) |%k, (%e, %ix, %oy, %ww)| {
    %off = u64.mul<wrap>(%k, @block:u64<wrap>)
    (%len, %ix1, %oy1, %w1) = call @name_chunk<I,Y>(x, %y, %off, @args %ix, %oy, %ww)
    %ok = u64.le(%len, %cap)
    (%status, %oy2, %w2) = gamma(%ok, then = {
      (%part, %rest, %sp, %sr) = region.split<Y -> P,R>(%y, %len, %oy1)
      (%written, %ew, %sp1, %wo) = io.write(fd, %part, %sp, %w1)
      %s = region.join<P,R -> Y>(%sp1, %sr)
      yield (%ew, %s, %wo)
    }, else = { yield (1:u32<wrap>, %oy1, %w1) })
    %success = u32.eq(%status, 0:u32<wrap>)
    %left = u64.sub<wrap>(%n, %off)
    %more = u64.gt(%left, @block:u64<wrap>)
    %go = bool.and(%success, %more)
    yield (continue = %go, next_e = %status, next_ix = %ix1, next_oy = %oy2, next_ww = %w2)
  }
  %wf = region.escape(Y -> world, %sy9, %w9)
  return (%err, %sx9, %wf)
}
