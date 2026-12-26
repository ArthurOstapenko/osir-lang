; Pack up to 32 rows as [K,32]. Repeat the first valid row for padding.
; All pitches are in elements. K is a positive multiple of 16.
define internal void @osir.tile.pack(ptr %x, i64 %pitch, i64 %rows, i64 %k, ptr %out) #405 {
entry:
  %p = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)
  br label %block
block:
  %j = phi i64 [0,%entry],[%next,%end]
  %base = getelementptr float, ptr %x, i64 %j
  br label %read
read:
  %r = phi i64 [0,%block],[%rn,%read]
  %rr = add i64 %r,16
  %ok = icmp ult i64 %r,%rows
  %ok2 = icmp ult i64 %rr,%rows
  %a = select i1 %ok,i64 %r,i64 0
  %b = select i1 %ok2,i64 %rr,i64 0
  %i = mul i64 %a,%pitch
  %l = mul i64 %b,%pitch
  %x0 = getelementptr float, ptr %base, i64 %i
  %x1 = getelementptr float, ptr %base, i64 %l
  %lane = trunc i64 %r to i32
  call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %p,ptr %x0,i32 0,i32 %lane)
  call void @llvm.aarch64.sme.ld1w.horiz(<vscale x 4 x i1> %p,ptr %x1,i32 1,i32 %lane)
  %rn = add i64 %r,1
  %more = icmp ult i64 %rn,16
  br i1 %more,label %read,label %write
write:
  %c = phi i64 [0,%read],[%cn,%write]
  %col = add i64 %j,%c
  %off = mul i64 %col,32
  %dst = getelementptr float,ptr %out,i64 %off
  %dst2 = getelementptr float,ptr %dst,i64 16
  %cl = trunc i64 %c to i32
  call void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1> %p,ptr %dst,i32 0,i32 %cl)
  call void @llvm.aarch64.sme.st1w.vert(<vscale x 4 x i1> %p,ptr %dst2,i32 1,i32 %cl)
  %cn = add i64 %c,1
  %again = icmp ult i64 %cn,16
  br i1 %again,label %write,label %end
end:
  %next = add i64 %j,16
  %loop = icmp ult i64 %next,%k
  br i1 %loop,label %block,label %done
done:
  ret void
}

; Product [32,K] x [K,cols] -> [32,cols]. Right operand has strides
; (step, stride, gap, 1) for (panel, depth, half-panel, lane).
define internal void @osir.tile.product(ptr %a, ptr %b, i64 %k, i64 %stride, i64 %step, i64 %gap, i64 %cols, ptr %out, i64 %pitch) #405 {
entry:
  %p = call <vscale x 4 x i1> @llvm.aarch64.sve.ptrue.nxv4i1(i32 31)
  %half = mul i64 %pitch,16
  br label %block
block:
  %j = phi i64 [0,%entry],[%next,%end]
  %panel = phi ptr [%b,%entry],[%bn,%end]
  %right = getelementptr float,ptr %panel,i64 %gap
  call void @llvm.aarch64.sme.zero(i32 255)
  br label %dot
dot:
  %d = phi i64 [0,%block],[%dn,%dot]
  %da = mul i64 %d,32
  %db = mul i64 %d,%stride
  %x0 = getelementptr float,ptr %a,i64 %da
  %x1 = getelementptr float,ptr %x0,i64 16
  %y0 = getelementptr float,ptr %panel,i64 %db
  %y1 = getelementptr float,ptr %right,i64 %db
  %u = load <vscale x 4 x float>,ptr %x0,align 4
  %v = load <vscale x 4 x float>,ptr %x1,align 4
  %x = load <vscale x 4 x float>,ptr %y0,align 4
  %y = load <vscale x 4 x float>,ptr %y1,align 4
  call void @llvm.aarch64.sme.mopa.nxv4f32(i32 0,<vscale x 4 x i1> %p,<vscale x 4 x i1> %p,<vscale x 4 x float> %u,<vscale x 4 x float> %x)
  call void @llvm.aarch64.sme.mopa.nxv4f32(i32 1,<vscale x 4 x i1> %p,<vscale x 4 x i1> %p,<vscale x 4 x float> %u,<vscale x 4 x float> %y)
  call void @llvm.aarch64.sme.mopa.nxv4f32(i32 2,<vscale x 4 x i1> %p,<vscale x 4 x i1> %p,<vscale x 4 x float> %v,<vscale x 4 x float> %x)
  call void @llvm.aarch64.sme.mopa.nxv4f32(i32 3,<vscale x 4 x i1> %p,<vscale x 4 x i1> %p,<vscale x 4 x float> %v,<vscale x 4 x float> %y)
  %dn = add i64 %d,1
  %more = icmp ult i64 %dn,%k
  br i1 %more,label %dot,label %write
write:
  %r = phi i64 [0,%dot],[%rn,%write]
  %start = mul i64 %r,%pitch
  %off = add i64 %start,%j
  %w0 = getelementptr float,ptr %out,i64 %off
  %w1 = getelementptr float,ptr %w0,i64 16
  %w2 = getelementptr float,ptr %w0,i64 %half
  %w3 = getelementptr float,ptr %w2,i64 16
  %lane = trunc i64 %r to i32
  call void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1> %p,ptr %w0,i32 0,i32 %lane)
  call void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1> %p,ptr %w1,i32 1,i32 %lane)
  call void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1> %p,ptr %w2,i32 2,i32 %lane)
  call void @llvm.aarch64.sme.st1w.horiz(<vscale x 4 x i1> %p,ptr %w3,i32 3,i32 %lane)
  %rn = add i64 %r,1
  %again = icmp ult i64 %rn,16
  br i1 %again,label %write,label %end
end:
  %next = add i64 %j,32
  %bn = getelementptr float,ptr %panel,i64 %step
  %loop = icmp ult i64 %next,%cols
  br i1 %loop,label %block,label %done
done:
  ret void
}
