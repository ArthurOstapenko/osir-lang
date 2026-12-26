; Each producer sees exactly len(input) + extra bytes, even on a short tail.
fn @name_chunk<I,O>(x: slice<I, @access, u8<wrap>>, y: slice<O, mut, u8<wrap>>,
    off: u64<wrap>, @params sx: st<I>, sy: st<O>, w: st<world>)
    -> (len: u64<wrap>, sx': st<I>, sy': st<O>, w': st<world>)
where disjoint(I,O)
{
  (%prefix, %rest, %sp, %sr) = region.split<I -> P,R>(x, @skip, sx)
  %remaining = slice.len(%rest)
  %n = u64.min(%remaining, @block:u64<wrap>)
  (%chunk, %tail, %si, %st) = region.split<R -> C,T>(%rest, %n, %sr)
  %cap = u64.add<wrap>(%n, @extra:u64<wrap>)
  (%dst, %unused, %sd, %su) = region.split<O -> D,U>(y, %cap, sy)
  ; The first use of each allocation already has zero semantics.
  %used = u64.ge(off, @reuse:u64<wrap>)
  %clean = gamma(%used, then = {
    %cleared = par_for<D>(out = (%dst, %sd)) |%j| { yield 0:u8<wrap> }
    yield %cleared
  }, else = { yield %sd })
  (%bytes, %si1, %sd1, %w1) = call @producer<C,D>(%chunk, %dst, @args %si, %clean, w)
  %sr1 = region.join<C,T -> R>(%si1, %st)
  %sx1 = region.join<P,R -> I>(%sp, %sr1)
  %sy1 = region.join<D,U -> O>(%sd1, %su)
  %fits = u64.le(%bytes, %cap)
  %length = select(%fits, %bytes, 18446744073709551615:u64<wrap>)
  return (%length, %sx1, %sy1, %w1)
}
