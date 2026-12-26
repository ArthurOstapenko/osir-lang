  ; The first row supplies a maximum. Then score row r while normalizing
  ; row r-1. The two rows never overlap (pitch m >= round_up(n, 4)).
  %last = sub i64 %n,1
  %first_table = getelementptr i32,ptr %iq,i64 %last
  %first_max = call float @$FN.bias(ptr %s,ptr %c,ptr %p,ptr %first_table,i64 %n)
  %single = icmp eq i64 %rows,1
  %cols = and i64 %n,-4
  %small = icmp eq i64 %cols,0
  br i1 %single,label %drain,label %pair
pair:
  %r = phi i64 [1,%block],[%rn,%tails]
  %prev = phi ptr [%s,%block],[%z,%tails]
  %prior_max = phi float [%first_max,%block],[%largest,%tails]
  %lane = insertelement <4 x float> poison,float %prior_max,i32 0
  %mx = shufflevector <4 x float> %lane,<4 x float> poison,<4 x i32> zeroinitializer
  %z = getelementptr float,ptr %prev,i64 %m
  %rb = mul i64 %r,$B
  %cp = getelementptr float,ptr %c,i64 %rb
  %table = getelementptr i32,ptr %first_table,i64 %r
  br i1 %small,label %tails,label %combined
combined:
  %col = phi i64 [0,%pair],[%cn,%combined]
  %sum = phi <4 x float> [zeroinitializer,%pair],[%sn,%combined]
  %max = phi <4 x float> [splat (float 0xFFF0000000000000),%pair],[%mn,%combined]
  %sn = call <4 x float> @osir.tile.normalize.step(ptr %prev,i64 %col,<4 x float> %mx,<4 x float> %sum)
  %mn = call <4 x float> @$FN.bias.step(ptr %z,ptr %cp,ptr %p,ptr %table,i64 %col,<4 x float> %max)
  %cn = add i64 %col,4
  %more = icmp ult i64 %cn,%cols
  br i1 %more,label %combined,label %tails$UNROLL
tails:
  %max4 = phi <4 x float> [splat (float 0xFFF0000000000000),%pair],[%mn,%combined]
  %sum4 = phi <4 x float> [zeroinitializer,%pair],[%sn,%combined]
  %largest = call float @$FN.bias.tail(ptr %z,ptr %cp,ptr %p,ptr %table,i64 %n,i64 %cols,<4 x float> %max4)
  %prior_sum = call float @osir.tile.normalize.tail(ptr %prev,i64 %n,i64 %cols,<4 x float> %mx,<4 x float> %sum4)
  %pr = sub i64 %r,1
  %place = getelementptr float,ptr %den,i64 %pr
  store float %prior_sum,ptr %place,align 4
  %rn = add i64 %r,1
  %morer = icmp ult i64 %rn,%rows
  br i1 %morer,label %pair,label %drain
drain:
  ; Includes tiles with just one row.
  %final_row = phi ptr [%s,%block],[%z,%tails]
  %final_max = phi float [%first_max,%block],[%largest,%tails]
  %final_sum = call float @osir.tile.normalize(ptr %final_row,i64 %n,float %final_max)
  %last_row = sub i64 %rows,1
  %final_place = getelementptr float,ptr %den,i64 %last_row
  store float %final_sum,ptr %final_place,align 4
  br label %context
