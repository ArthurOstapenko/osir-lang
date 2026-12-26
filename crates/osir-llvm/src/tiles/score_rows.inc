  br label %row
row:
  %r = phi i64 [0,%block],[%rn,%row]
  %rm = mul i64 %r,%m
  %rb = mul i64 %r,$B
  %ix = add i64 %n,%r
  %last = sub i64 %ix,1
  %z = getelementptr float,ptr %s,i64 %rm
  %cp = getelementptr float,ptr %c,i64 %rb
  %table = getelementptr i32,ptr %iq,i64 %last
  %largest = call float @$FN.bias(ptr %z,ptr %cp,ptr %p,ptr %table,i64 %n)
  %sum = call float @osir.tile.normalize(ptr %z,i64 %n,float %largest)
  %place = getelementptr float,ptr %den,i64 %r
  store float %sum,ptr %place,align 4
  %rn = add i64 %r,1
  %morer = icmp ult i64 %rn,%rows
  br i1 %morer,label %row,label %context
