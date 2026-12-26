; Per-function, per-thread private copies for independent rows.
@$FN.state = internal thread_local global $STATE
@$FN.copies = internal thread_local global [$LEN x float] zeroinitializer
define void @$FN(ptr %x, i64 %nx, ptr %y, i64 %ny) {
entry:
$GUARD
  call void @osir_rt_reuse_rows(ptr @$FN.compute, ptr %x, i64 %nx, ptr %y, i64 %ny, i64 $WIDTH, i64 $CAP, i64 $MODE, ptr @$FN.state, ptr @$FN.copies)
  ret void
}
