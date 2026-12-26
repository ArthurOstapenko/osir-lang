define internal i1 @$FN.equal(ptr %left, ptr %right, i64 %count) {
entry:
  br label %loop
loop:
  %i = phi i64 [0,%entry],[%next,%match]
  %a = getelementptr i32,ptr %left,i64 %i
  %b = getelementptr i32,ptr %right,i64 %i
  %x = load i32,ptr %a,align 4
  %y = load i32,ptr %b,align 4
  %same = icmp eq i32 %x,%y
  br i1 %same,label %match,label %miss
match:
  %next = add i64 %i,1
  %done = icmp eq i64 %next,%count
  br i1 %done,label %hit,label %loop
hit:
  ret i1 true
miss:
  ret i1 false
}
