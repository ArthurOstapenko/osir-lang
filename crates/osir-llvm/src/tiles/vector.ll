; Six consecutive queries per worker tile. Each full product has unit K
; stride on the left and prepacked 16-column panels on the right.
define internal void @$FN.product(ptr %a, i64 %lda, i64 %rows, ptr %w, i64 %depth, i64 %start, i64 %stop, ptr %out, i64 %pitch, float %scale) alwaysinline {
entry:
  %tmp = alloca [96 x float], align 32
  %d0 = insertelement <16 x float> poison, float %scale, i32 0
  %div = shufflevector <16 x float> %d0, <16 x float> poison, <16 x i32> zeroinitializer
  br label %panel
panel:
  %j = phi i64 [%start,%entry],[%jn,%next]
  %off = mul i64 %j,%depth
  %wp = getelementptr float,ptr %w,i64 %off
  store [96 x float] zeroinitializer, ptr %tmp, align 32
  call void @osir.gemm.mk6x16a.s1(ptr %a,i64 %lda,i64 %rows,i64 1,ptr %wp,i64 %depth,ptr %tmp)
  br label %write
write:
  %r = phi i64 [0,%panel],[%rn,%write]
  %ti = mul i64 %r,16
  %tp = getelementptr float,ptr %tmp,i64 %ti
  %x = load <16 x float>,ptr %tp,align 32
  %y = fdiv <16 x float> %x,%div
  %base = mul i64 %r,%pitch
  %col = add i64 %base,%j
  %op = getelementptr float,ptr %out,i64 %col
  store <16 x float> %y,ptr %op,align 4
  %rn = add i64 %r,1
  %more = icmp ult i64 %rn,%rows
  br i1 %more,label %write,label %next
next:
  %jn = add i64 %j,16
  %again = icmp ult i64 %jn,%stop
  br i1 %again,label %panel,label %exit
exit:
  ret void
}

; For monotone buckets the two endpoints bound the union of all rows.
define internal void @$FN.positions(ptr %a,ptr %w,ptr %out,ptr %idx,i64 %n,i64 %rows,i1 %sorted,float %scale) alwaysinline {
  %last = add i64 %n,%rows
  %end = sub i64 %last,2
  %pe = getelementptr i32,ptr %idx,i64 %end
  %lo = load i32,ptr %idx,align 4
  %hi = load i32,ptr %pe,align 4
  %l = and i32 %lo,-16
  %h = or i32 %hi,15
  %low = zext i32 %l to i64
  %high = zext i32 %h to i64
  %next = add i64 %high,1
  %first = select i1 %sorted,i64 %low,i64 0
  %stop = select i1 %sorted,i64 %next,i64 $B
  call void @$FN.product(ptr %a,i64 $W,i64 %rows,ptr %w,i64 $D,i64 %first,i64 %stop,ptr %out,i64 $PITCH,float %scale)
  ret void
}

; Only valid columns participate in either fold. Use the original Core
; exponential, including the clamps and NaN handling.
define internal float @$FN.normalize(ptr noalias %z,ptr %c,ptr %p,ptr %idx,i64 %n) alwaysinline {
entry:
  br label %bias
bias:
  %i = phi i64 [0,%entry],[%in,%bias]
  %neg = sub i64 0,%i
  %ip = getelementptr i32,ptr %idx,i64 %neg
  %b = load i32,ptr %ip,align 4
  %col = zext i32 %b to i64
  %off = mul i64 %i,$PITCH
  %j = add i64 %off,%col
  %cp = getelementptr float,ptr %c,i64 %col
  %pp = getelementptr float,ptr %p,i64 %j
  %zp = getelementptr float,ptr %z,i64 %i
  %cv = load float,ptr %cp,align 4
  %pv = load float,ptr %pp,align 4
  %dot = load float,ptr %zp,align 4
  %rel = fadd float %cv,%pv
  %score = fadd float %dot,%rel
  store float %score,ptr %zp,align 4
  %in = add i64 %i,1
  %more = icmp ult i64 %in,%n
  br i1 %more,label %bias,label %maximum
maximum:
  %m = phi i64 [0,%bias],[%mn,%maximum]
  %acc = phi float [0xC7D2CED320000000,%bias],[%mx,%maximum]
  %mp = getelementptr float,ptr %z,i64 %m
  %v = load float,ptr %mp,align 4
  %mx = call reassoc contract float @llvm.maximum.f32(float %acc,float %v)
  %mn = add i64 %m,1
  %next = icmp ult i64 %mn,%n
  br i1 %next,label %maximum,label %exp
exp:
  %e = phi i64 [0,%maximum],[%en,%exp]
  %ep = getelementptr float,ptr %z,i64 %e
  %x = load float,ptr %ep,align 4
  %dx = fsub float %x,%mx
  %ex = call float @$FN_exp(float %dx)
  store float %ex,ptr %ep,align 4
  %en = add i64 %e,1
  %again = icmp ult i64 %en,%n
  br i1 %again,label %exp,label %sum
sum:
  %s = phi i64 [0,%exp],[%sn,%sum]
  %total = phi float [0.0,%exp],[%val,%sum]
  %sp = getelementptr float,ptr %z,i64 %s
  %u = load float,ptr %sp,align 4
  %val = fadd reassoc contract float %total,%u
  %sn = add i64 %s,1
  %last = icmp ult i64 %sn,%n
  br i1 %last,label %sum,label %exit
exit:
  ret float %val
}

; Per worker: padded K and V panels, six score rows, n P2C rows and
; six C2P rows. One extra cache line per position row avoids set conflicts.
define internal void @$FN.heads(i64 %lo,i64 %hi,i64 %part,ptr %args) {
entry:
$LOAD
  %den = alloca [6 x float],align 32
  %ceil = add i64 %n,15
  %m = and i64 %ceil,-16
  %size = mul i64 %m,$SPACE
  %total = add i64 %size,$FIXED
  %bytes = mul i64 %total,4
  %keys = call ptr @osir_rt_scratch_alloc(i64 %bytes)
  %oom = icmp eq ptr %keys,null
  br i1 %oom,label %fail,label %init
fail:
  call void @llvm.trap()
  unreachable
init:
  %mk = mul i64 %m,$D
  %ms = mul i64 %m,6
  %mp = mul i64 %m,$PITCH
  %values = getelementptr float,ptr %keys,i64 %mk
  %s = getelementptr float,ptr %values,i64 %mk
  %p = getelementptr float,ptr %s,i64 %ms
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
  br label %pack
pack:
  %k = phi i64 [0,%head],[%kn,%pack]
  %ks = mul i64 %k,$W
  %kd = mul i64 %k,$D
  %kr = sub i64 %n,%k
  %nrk = call i64 @llvm.umin.i64(i64 %kr,i64 16)
  %src = getelementptr float,ptr %key,i64 %ks
  %dst = getelementptr float,ptr %keys,i64 %kd
  call void @osir.gemm.pack.t8x16(ptr %src,i64 $W,i64 %nrk,i64 $D,ptr %dst,i64 16)
  %kn = add i64 %k,16
  %morek = icmp ult i64 %kn,%n
  br i1 %morek,label %pack,label %divide
divide:
  %d = phi i64 [0,%pack],[%dn,%divide]
  %dp = getelementptr float,ptr %keys,i64 %d
  %kv = load float,ptr %dp,align 4
  %scaled = fdiv float %kv,%scale
  store float %scaled,ptr %dp,align 4
  %dn = add i64 %d,1
  %again = icmp ult i64 %dn,%mk
  br i1 %again,label %divide,label %packv
packv:
  %a = phi i64 [0,%divide],[%an,%vnext]
  %base = mul i64 %a,%n
  br label %vl
vl:
  %t = phi i64 [0,%packv],[%tn,%vl]
  %t0 = mul i64 %t,$W
  %t1 = add i64 %t0,%a
  %t2 = mul i64 %t,16
  %t3 = add i64 %base,%t2
  %vp = getelementptr float,ptr %value,i64 %t1
  %vt = getelementptr float,ptr %values,i64 %t3
  %vv = load <16 x float>,ptr %vp,align 4
  store <16 x float> %vv,ptr %vt,align 4
  %tn = add i64 %t,1
  %moret = icmp ult i64 %tn,%n
  br i1 %moret,label %vl,label %vnext
vnext:
  %an = add i64 %a,16
  %morea = icmp ult i64 %an,$D
  br i1 %morea,label %packv,label %prepare
prepare:
  %j = phi i64 [0,%vnext],[%jn,%prepare]
  %kj = mul i64 %j,$W
  %kb = mul i64 %j,$PITCH
  %left = sub i64 %n,%j
  %nr = call i64 @llvm.umin.i64(i64 %left,i64 6)
  %reverse = sub i64 %left,%nr
  %ip = getelementptr i32,ptr %idx,i64 %reverse
  %kp = getelementptr float,ptr %key,i64 %kj
  %pp = getelementptr float,ptr %p,i64 %kb
  call void @$FN.positions(ptr %kp,ptr %pqh,ptr %pp,ptr %ip,i64 %n,i64 %nr,i1 %sorted,float %scale)
  %jn = add i64 %j,6
  %morej = icmp ult i64 %jn,%n
  br i1 %morej,label %prepare,label %block
block:
  %i = phi i64 [0,%prepare],[%in,%next]
  %rem = sub i64 %n,%i
  %rows = call i64 @llvm.umin.i64(i64 %rem,i64 6)
  %qw = mul i64 %i,$W
  %qp = getelementptr float,ptr %query,i64 %qw
  %op = getelementptr float,ptr %res,i64 %qw
  %iq = getelementptr i32,ptr %idx,i64 %i
  call void @$FN.positions(ptr %qp,ptr %pkh,ptr %c,ptr %iq,i64 %n,i64 %rows,i1 %sorted,float %scale)
  call void @$FN.product(ptr %qp,i64 $W,i64 %rows,ptr %keys,i64 $D,i64 0,i64 %m,ptr %s,i64 %m,float 1.0)
  br label %row
row:
  %r = phi i64 [0,%block],[%rn,%row]
  %rm = mul i64 %r,%m
  %rb = mul i64 %r,$PITCH
  %ix = add i64 %n,%r
  %last = sub i64 %ix,1
  %z = getelementptr float,ptr %s,i64 %rm
  %cp = getelementptr float,ptr %c,i64 %rb
  %table = getelementptr i32,ptr %iq,i64 %last
  %sum = call float @$FN.normalize(ptr %z,ptr %cp,ptr %p,ptr %table,i64 %n)
  %place = getelementptr float,ptr %den,i64 %r
  store float %sum,ptr %place,align 4
  %rn = add i64 %r,1
  %morer = icmp ult i64 %rn,%rows
  br i1 %morer,label %row,label %context
context:
  call void @$FN.product(ptr %s,i64 %m,i64 %rows,ptr %values,i64 %n,i64 0,i64 $D,ptr %op,i64 $W,float 1.0)
  br label %write
write:
  %u = phi i64 [0,%context],[%un,%written]
  %uo = mul i64 %u,$W
  %out = getelementptr float,ptr %op,i64 %uo
  %pd = getelementptr float,ptr %den,i64 %u
  %f = load float,ptr %pd,align 4
  br label %copy
copy:
  %col = phi i64 [0,%write],[%cn,%copy]
  %to = getelementptr float,ptr %out,i64 %col
  %orig = load float,ptr %to,align 4
  %ratio = fdiv float %orig,%f
  store float %ratio,ptr %to,align 4
  %cn = add i64 %col,1
  %morec = icmp ult i64 %cn,$D
  br i1 %morec,label %copy,label %written
written:
  %un = add i64 %u,1
  %moreu = icmp ult i64 %un,%rows
  br i1 %moreu,label %write,label %next
next:
  %in = add i64 %i,6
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
