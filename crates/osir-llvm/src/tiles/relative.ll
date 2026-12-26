; Relative projections: only panels intersecting the union of the rows'
; bucket intervals. Unsorted indices require all panels.
define internal void @$FN.positions(ptr %a, ptr %w, ptr %out, ptr %idx, i64 %n, i64 %rows, i1 %sorted, float %scale) alwaysinline {
  %last = add i64 %n,%rows
  %end = sub i64 %last,2
  %pe = getelementptr i32,ptr %idx,i64 %end
  %lo = load i32,ptr %idx,align 4
  %hi = load i32,ptr %pe,align 4
  %l = and i32 %lo,-32
  %h = or i32 %hi,31
  %low = zext i32 %l to i64
  %high = zext i32 %h to i64
  %next = add i64 %high,1
  %first = select i1 %sorted,i64 %low,i64 0
  %stop = select i1 %sorted,i64 %next,i64 $B
  %cols = sub i64 %stop,%first
  %off = mul i64 %first,$D
  %wp = getelementptr float,ptr %w,i64 %off
  %dst = getelementptr float,ptr %out,i64 %first
  call void @osir.tile.product(ptr %a,ptr %wp,i64 $D,i64 16,i64 $TILE,i64 $HALF,i64 %cols,ptr %dst,i64 $B)
  %v = insertelement <4 x float> poison,float %scale,i32 0
  %den = shufflevector <4 x float> %v,<4 x float> poison,<4 x i32> zeroinitializer
  br label %row
row:
  %r = phi i64 [0,%0],[%rn,%done]
  %base = mul i64 %r,$B
  %p = getelementptr float,ptr %dst,i64 %base
  br label %divide
divide:
  %i = phi i64 [0,%row],[%in,%divide]
  %at = getelementptr float,ptr %p,i64 %i
  %x = load <4 x float>,ptr %at,align 4
  %y = fdiv <4 x float> %x,%den
  store <4 x float> %y,ptr %at,align 4
  %in = add i64 %i,4
  %more = icmp ult i64 %in,%cols
  br i1 %more,label %divide,label %done
done:
  %rn = add i64 %r,1
  %again = icmp ult i64 %rn,%rows
  br i1 %again,label %row,label %exit
exit:
  ret void
}

define internal <4 x float> @$FN.bias.step(ptr %z,ptr %c,ptr %p,ptr %idx,i64 %i,<4 x float> %max) alwaysinline {
  %neg = sub i64 0,%i
  %ip = getelementptr i32,ptr %idx,i64 %neg
  %off = mul i64 %i,$B
  %pp = getelementptr float,ptr %p,i64 %off
$GATHER
  %ptr = getelementptr float,ptr %z,i64 %i
  %val = load <4 x float>,ptr %ptr,align 4
  %score = fadd <4 x float> %val,%bias3
  store <4 x float> %score,ptr %ptr,align 4
  %mn = call <4 x float> @llvm.maximum.v4f32(<4 x float> %max,<4 x float> %score)
  ret <4 x float> %mn
}

define internal float @$FN.bias(ptr %z,ptr %c,ptr %p,ptr %idx,i64 %n) alwaysinline {
  %end = and i64 %n,-4
  %small = icmp eq i64 %end,0
  br i1 %small,label %tail,label %loop
loop:
  %i = phi i64 [0,%0],[%in,%loop]
  %max = phi <4 x float> [splat (float 0xFFF0000000000000),%0],[%mn,%loop]
  %mn = call <4 x float> @$FN.bias.step(ptr %z,ptr %c,ptr %p,ptr %idx,i64 %i,<4 x float> %max)
  %in = add i64 %i,4
  %more = icmp ult i64 %in,%end
  br i1 %more,label %loop,label %tail
tail:
  %v = phi <4 x float> [splat (float 0xFFF0000000000000),%0],[%mn,%loop]
  %largest = call float @$FN.bias.tail(ptr %z,ptr %c,ptr %p,ptr %idx,i64 %n,i64 %end,<4 x float> %v)
  ret float %largest
}

define internal float @$FN.bias.tail(ptr %z,ptr %c,ptr %p,ptr %idx,i64 %n,i64 %end,<4 x float> %v) alwaysinline {
tail:
  %m = call float @llvm.vector.reduce.fmax.v4f32(<4 x float> %v)
  %done = icmp eq i64 %end,%n
  br i1 %done,label %exit,label %rest
rest:
  %j = phi i64 [%end,%tail],[%jn,%rest]
  %mx = phi float [%m,%tail],[%next,%rest]
  %s = sub i64 0,%j
  %ix = getelementptr i32,ptr %idx,i64 %s
  %b32 = load i32,ptr %ix,align 4
  %b = zext i32 %b32 to i64
  %cp = getelementptr float,ptr %c,i64 %b
  %po = mul i64 %j,$B
  %pi = add i64 %po,%b
  %pt = getelementptr float,ptr %p,i64 %pi
  %cx = load float,ptr %cp,align 4
  %px = load float,ptr %pt,align 4
  %rel = fadd float %cx,%px
  %zp = getelementptr float,ptr %z,i64 %j
  %dot = load float,ptr %zp,align 4
  %result = fadd float %dot,%rel
  store float %result,ptr %zp,align 4
  %next = call float @llvm.maximum.f32(float %mx,float %result)
  %jn = add i64 %j,1
  %again = icmp ult i64 %jn,%n
  br i1 %again,label %rest,label %exit
exit:
  %largest = phi float [%m,%tail],[%next,%rest]
  ret float %largest
}

; Each worker owns a linear workspace. The two score tiles have a padded
; pitch m, but both softmax and the context reduction stop exactly at n.
define internal void @$FN.heads(i64 %lo,i64 %hi,i64 %part,ptr %args) {
entry:
$LOAD
  %q = alloca [$TILE x float],align 64
  %ctx = alloca [$TILE x float],align 64
  %den = alloca [32 x float],align 64
  %vscale = insertelement <4 x float> poison,float %scale,i32 0
  %sv = shufflevector <4 x float> %vscale,<4 x float> poison,<4 x i32> zeroinitializer
  %ceil = add i64 %n,31
  %m = and i64 %ceil,-32
  %size = mul i64 %m,$STRIP
  %total = add i64 %size,$BIAS
  %bytes = mul i64 %total,4
  %keys = call ptr @osir_rt_scratch_alloc(i64 %bytes)
  %oom = icmp eq ptr %keys,null
  br i1 %oom,label %fail,label %init
fail:
  call void @llvm.trap()
  unreachable
init:
  %mk = mul i64 %m,$D
  %ms = mul i64 %m,32
  %mp = mul i64 %m,$B
  %s = getelementptr float,ptr %keys,i64 %mk
  %e = getelementptr float,ptr %s,i64 %ms
  %p = getelementptr float,ptr %e,i64 %ms
  %c = getelementptr float,ptr %p,i64 %mp
  br label %head
head:
  %h = phi i64 [%lo,%init],[%hn,%end]
  %hd = mul i64 %h,$D
  %hb = mul i64 %hd,$B
  %query = getelementptr float,ptr %xq,i64 %hd
  %key = getelementptr float,ptr %xk,i64 %hd
  %value = getelementptr float,ptr %v,i64 %hd
  %res = getelementptr float,ptr %y,i64 %hd
  %pkh = getelementptr float,ptr %pk,i64 %hb
  %pqh = getelementptr float,ptr %pq,i64 %hb
  br label %prepare
prepare:
  %j = phi i64 [0,%head],[%jn,%kdone]
  %kj = mul i64 %j,$W
  %kd = mul i64 %j,$D
  %kb = mul i64 %j,$B
  %kr = sub i64 %n,%j
  %nr = call i64 @llvm.umin.i64(i64 %kr,i64 32)
  %reverse = sub i64 %kr,%nr
  %ip = getelementptr i32,ptr %idx,i64 %reverse
  %src = getelementptr float,ptr %key,i64 %kj
  %dst = getelementptr float,ptr %keys,i64 %kd
  %pp = getelementptr float,ptr %p,i64 %kb
  call void @osir.tile.pack(ptr %src,i64 $W,i64 %nr,i64 $D,ptr %dst)
  call void @$FN.positions(ptr %dst,ptr %pqh,ptr %pp,ptr %ip,i64 %n,i64 %nr,i1 %sorted,float %scale)
  br label %scale_k
scale_k:
  %d = phi i64 [0,%prepare],[%dn,%scale_k]
  %dp = getelementptr float,ptr %dst,i64 %d
  %kv = load <4 x float>,ptr %dp,align 4
  %scaled = fdiv <4 x float> %kv,%sv
  store <4 x float> %scaled,ptr %dp,align 4
  %dn = add i64 %d,4
  %again = icmp ult i64 %dn,$TILE
  br i1 %again,label %scale_k,label %kdone
kdone:
  %jn = add i64 %j,32
  %morek = icmp ult i64 %jn,%n
  br i1 %morek,label %prepare,label %block
block:
  %i = phi i64 [0,%kdone],[%in,%next]
  %rem = sub i64 %n,%i
  %rows = call i64 @llvm.umin.i64(i64 %rem,i64 32)
  %qw = mul i64 %i,$W
  %qp = getelementptr float,ptr %query,i64 %qw
  %op = getelementptr float,ptr %res,i64 %qw
  %iq = getelementptr i32,ptr %idx,i64 %i
  call void @osir.tile.pack(ptr %qp,i64 $W,i64 %rows,i64 $D,ptr %q)
  call void @$FN.positions(ptr %q,ptr %pkh,ptr %c,ptr %iq,i64 %n,i64 %rows,i1 %sorted,float %scale)
  call void @osir.tile.product(ptr %q,ptr %keys,i64 $D,i64 32,i64 $TILE,i64 16,i64 %m,ptr %s,i64 %m)
$ROWS
context:
  call void @osir.tile.pack(ptr %s,i64 %m,i64 %rows,i64 %m,ptr %e)
  call void @osir.tile.product(ptr %e,ptr %value,i64 %n,i64 $W,i64 32,i64 16,i64 $D,ptr %ctx,i64 $D)
  br label %write
write:
  %u = phi i64 [0,%context],[%un,%written]
  %uo = mul i64 %u,$W
  %uc = mul i64 %u,$D
  %out = getelementptr float,ptr %op,i64 %uo
  %temp = getelementptr float,ptr %ctx,i64 %uc
  %pd = getelementptr float,ptr %den,i64 %u
  %f = load float,ptr %pd,align 4
  br label %copy
copy:
  %a = phi i64 [0,%write],[%an,%copy]
  %from = getelementptr float,ptr %temp,i64 %a
  %to = getelementptr float,ptr %out,i64 %a
  %orig = load float,ptr %from,align 4
  %ratio = fdiv float %orig,%f
  store float %ratio,ptr %to,align 4
  %an = add i64 %a,1
  %morea = icmp ult i64 %an,$D
  br i1 %morea,label %copy,label %written
written:
  %un = add i64 %u,1
  %moreu = icmp ult i64 %un,%rows
  br i1 %moreu,label %write,label %next
next:
  %in = add i64 %i,32
  %morei = icmp ult i64 %in,%n
  br i1 %morei,label %block,label %end
end:
  %hn = add i64 %h,1
  %moreh = icmp ult i64 %hn,%hi
  br i1 %moreh,label %head,label %finish
finish:
  call void @osir_rt_scratch_free(ptr %keys)
  ret void
}
