; Four complete snapshots. The fifth slice is only a traversal bound.
@$FN.state = internal thread_local global [21 x i64] zeroinitializer
@$FN.copies = internal thread_local global [$LEN x i32] zeroinitializer
define void @$FN(ptr %x, i64 %nx, ptr %r, i64 %nr, ptr %c, i64 %nc, ptr %p, i64 %np, ptr %s, i64 %ns, ptr %y, i64 %ny) {
entry:
  call void @osir_rt_memo_bias(ptr @$FN.compute, ptr %x, i64 %nx, ptr %r, i64 %nr, ptr %c, i64 %nc, ptr %p, i64 %np, ptr %s, i64 %ns, ptr %y, i64 %ny, i64 $CAP, ptr @$FN.state, ptr @$FN.copies)
  ret void
}
