; One complete set of parameters per function and thread.
@$FN.state = internal thread_local global $STATE
@$FN.copies = internal thread_local global [$LEN x float] zeroinitializer
$GLOBALS
$EQUAL
define internal void @$FN.cached(ptr %x, i64 %nx, ptr %y, i64 %ny) {
  call void @$FN.compute(ptr %x, i64 %nx, $CACHEDptr %y, i64 %ny)
  ret void
}

define void @$FN(ptr %x, i64 %nx, $ARGSptr %y, i64 %ny) {
entry:
  %nonempty = icmp sgt i64 %nx, 0
  %fits = icmp ule i64 %nx, $CAP
  %matched = icmp eq i64 %nx, %ny
  %tail = urem i64 %nx, $WIDTH
  %full = icmp eq i64 %tail, 0
  %a = and i1 %nonempty, %fits
  %b = and i1 %matched, %full
  %valid0 = and i1 %a, %b
$SIZES
  br i1 %valid$COUNT, label %check, label %fallback
fallback:
  call void @$FN.compute(ptr %x, i64 %nx, $PASSptr %y, i64 %ny)
  ret void
check:
  %seen = load i64, ptr @$FN.state
  %same0 = icmp ne i64 %seen, 0
$COMPARE
  br i1 %same$COUNT, label %ready, label %replace
replace:
  store $STATE, ptr @$FN.state
$COPY
  br label %ready
ready:
  call void @osir_rt_reuse_rows(ptr @$FN.cached, ptr %x, i64 %nx, ptr %y, i64 %ny, i64 $WIDTH, i64 $CAP, i64 $MODE, ptr @$FN.state, ptr @$FN.copies)
  ret void
}
