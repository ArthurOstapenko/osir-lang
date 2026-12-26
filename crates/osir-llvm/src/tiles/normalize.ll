define internal <4 x float> @osir.tile.normalize.step(ptr %z,i64 %i,<4 x float> %mx,<4 x float> %sum) alwaysinline {
  %p = getelementptr float,ptr %z,i64 %i
  %x = load <4 x float>,ptr %p,align 4
  %dx = fsub <4 x float> %x,%mx
  %ex = call <4 x float> @osir.tile.exp(<4 x float> %dx)
  store <4 x float> %ex,ptr %p,align 4
  %sn = fadd <4 x float> %sum,%ex
  ret <4 x float> %sn
}

; z has padded capacity. Only valid columns contribute to the denominator.
define internal float @osir.tile.normalize(ptr %z, i64 %n, float %max) alwaysinline {
  %lane = insertelement <4 x float> poison,float %max,i32 0
  %mx = shufflevector <4 x float> %lane,<4 x float> poison,<4 x i32> zeroinitializer
  %end = and i64 %n,-4
  %small = icmp eq i64 %end,0
  br i1 %small,label %tail,label %loop
loop:
  %i = phi i64 [0,%0],[%in,%loop]
  %sum = phi <4 x float> [zeroinitializer,%0],[%sn,%loop]
  %sn = call <4 x float> @osir.tile.normalize.step(ptr %z,i64 %i,<4 x float> %mx,<4 x float> %sum)
  %in = add i64 %i,4
  %more = icmp ult i64 %in,%end
  br i1 %more,label %loop,label %tail$UNROLL
tail:
  %v = phi <4 x float> [zeroinitializer,%0],[%sn,%loop]
  %total = call float @osir.tile.normalize.tail(ptr %z,i64 %n,i64 %end,<4 x float> %mx,<4 x float> %v)
  ret float %total
}

define internal float @osir.tile.normalize.tail(ptr %z,i64 %n,i64 %end,<4 x float> %mx,<4 x float> %v) alwaysinline {
tail:
  %v0 = extractelement <4 x float> %v,i32 0
  %v1 = extractelement <4 x float> %v,i32 1
  %v2 = extractelement <4 x float> %v,i32 2
  %v3 = extractelement <4 x float> %v,i32 3
  %s0 = fadd float %v0,%v1
  %s1 = fadd float %v2,%v3
  %s = fadd float %s0,%s1
  %done = icmp eq i64 %n,%end
  br i1 %done,label %exit,label %rest
rest:
  %last = getelementptr float,ptr %z,i64 %end
  %raw = load <4 x float>,ptr %last,align 4
  %diff = fsub <4 x float> %raw,%mx
  %ee = call <4 x float> @osir.tile.exp(<4 x float> %diff)
  store <4 x float> %ee,ptr %last,align 4
  br label %add
add:
  %j = phi i64 [%end,%rest],[%jn,%add]
  %acc = phi float [%s,%rest],[%an,%add]
  %at = getelementptr float,ptr %z,i64 %j
  %item = load float,ptr %at,align 4
  %an = fadd float %acc,%item
  %jn = add i64 %j,1
  %again = icmp ult i64 %jn,%n
  br i1 %again,label %add,label %exit
exit:
  %total = phi float [%s,%tail],[%an,%add]
  ret float %total
}
