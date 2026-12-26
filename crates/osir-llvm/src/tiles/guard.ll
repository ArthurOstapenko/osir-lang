; Check the whole ABI before writing anything. Partial slices, degenerate
; shapes or out-of-range buckets retain the original checked Core semantics.
define void @$FN(ptr %xq,i64 %nq,ptr %xk,i64 %nk,ptr %pk,i64 %npk,ptr %pq,i64 %npq,ptr %idx,i64 %ni,ptr %v,i64 %nv,ptr %y,i64 %ny,float %scale) {
entry:
  %n = udiv i64 %nq,$W
  %full = mul i64 %n,$W
  %twice = mul i64 %n,2
  %len = sub i64 %twice,1
  %valid = icmp ult i64 %n,16777216
  %nonempty = icmp ne i64 %n,0
  %ok = and i1 %valid,%nonempty
$CHECK
  br i1 %ok6,label %inspect,label %fallback
inspect:
  %i = phi i64 [0,%entry],[%in,%check]
  %ordered = phi i1 [true,%entry],[%sorted,%check]
  %prev = phi i32 [0,%entry],[%b,%check]
  %at = getelementptr i32,ptr %idx,i64 %i
  %b = load i32,ptr %at,align 4
  %bounds = icmp ult i32 %b,$B
  br i1 %bounds,label %check,label %fallback
check:
  %inc = icmp uge i32 %b,%prev
  %sorted = and i1 %ordered,%inc
  %in = add i64 %i,1
  %more = icmp ult i64 %in,%ni
  br i1 %more,label %inspect,label %run
run:
  %args = alloca [10 x i64],align 8
$STORE
  %parts = call i64 @osir_rt_par_for_parts(i64 $HEADS,i64 $THREADS,i64 1,ptr @$FN.heads,ptr %args)
  ret void
fallback:
  call void @$FN.reference(ptr %xq,i64 %nq,ptr %xk,i64 %nk,ptr %pk,i64 %npk,ptr %pq,i64 %npq,ptr %idx,i64 %ni,ptr %v,i64 %nv,ptr %y,i64 %ny,float %scale)
  ret void
}
