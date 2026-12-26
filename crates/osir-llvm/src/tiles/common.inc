declare i64 @llvm.umin.i64(i64, i64)
declare i64 @osir_rt_par_for_parts(i64, i64, i64, ptr, ptr)
declare noalias ptr @osir_rt_scratch_alloc(i64 noundef) nounwind
declare void @llvm.trap() cold noreturn nounwind
declare void @osir_rt_scratch_free(ptr nocapture noundef) nounwind
declare float @llvm.maximum.f32(float, float)
