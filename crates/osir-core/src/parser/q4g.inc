
    %ng = u64.shr<wrap>($K, 5:u64<wrap>)
    %nh = u64.shr<wrap>($K, 1:u64<wrap>)
    %nb = u64.shr<wrap>($K, 8:u64<wrap>)
    %gl = u64.min<wrap>($K, 32:u64<wrap>)
    %xgb = u64.shr<wrap>(%xb, 5:u64<wrap>)
    %qb = u64.mul<wrap>(%o, %nh)
    %gb = u64.mul<wrap>(%o, %ng)
    %bb = u64.mul<wrap>(%o, %nb)
    %acc = fold<+, f32<reassoc(ulp=4)>>(0..%ng, init = 0.0:f32<reassoc(ulp=4)>) |%g| {
      %c = u64.shr<wrap>(%g, 1:u64<wrap>)
      %odd = u64.and(%g, 1:u64<wrap>)
      %sh64 = u64.shl<wrap>(%odd, 2:u64<wrap>)
      %sh = cast<u32<wrap>>(%sh64)
      %cq = u64.shl<wrap>(%c, 5:u64<wrap>)
      %qg = u64.add<wrap>(%qb, %cq)
      %g32 = u64.shl<wrap>(%g, 5:u64<wrap>)
      %xg = u64.add<wrap>(%xb, %g32)
      $FOLD |%l| {
        %qi = u64.add<wrap>(%qg, %l)
        %xi = u64.add<wrap>(%xg, %l)
        %byte = cast<u32<wrap>>(qs[%qi])
        %sv = u32.shr<wrap>(%byte, %sh)
        %q = u32.and(%sv, 15:u32<wrap>)
        $PRODUCT
        yield %p
      }
      $RESCALE
      %b = u64.shr<wrap>(%g, 3:u64<wrap>)
      %bi = u64.add<wrap>(%bb, %b)
      %gi = u64.add<wrap>(%gb, %g)
      %scf = cast<f32<reassoc(ulp=4)>>(sc[%gi])
      %mnf = cast<f32<reassoc(ulp=4)>>(mn[%gi])
      %s = f32.mul<reassoc(ulp=4)>(d[%bi], %scf)
      %m = f32.mul<reassoc(ulp=4)>(dm[%bi], %mnf)
      %xsi = u64.add<wrap>(%xgb, %g)
      %pos = f32.mul<reassoc(ulp=4)>(%s, %dot)
      %neg = f32.mul<reassoc(ulp=4)>(%m, xs[%xsi])
      %term = f32.sub<reassoc(ulp=4)>(%pos, %neg)
      yield %term
    }
