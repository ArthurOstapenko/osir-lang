    %rest = u64.sub<wrap>(%n, %first)
    %second = u64.min(%rest, @block:u64<wrap>)
    %cb = u64.add<wrap>(%second, @extra:u64<wrap>)
    (%xb, %sxb) = region.alloc<IB>(%second, u8<wrap>)
    (%yb, %syb) = region.alloc<OB>(%cb, u8<wrap>)
    (%rh, %pr, %w0) = io.read_start<RA>(src, %xa, 0:u64<wrap>, %first, %sxa, @world)
    (%wh, %pw, %w1) = io.write_start<WB>(fd, %yb, 0:u64<wrap>, %syb, %w0)
    (%err, %rh9, %pr9, %sx9, %wh9, %pw9, %sy9, %w9) = theta_while(max = %n,
      init = (0:u32<wrap>, %rh, %pr, %sxb, %wh, %pw, %sya, %w1))
      |%k, (%ea, %rha, %pra, %ixb, %whb, %pwb, %oya, %wa)| {
      %offa = u64.mul<wrap>(%k, @reuse:u64<wrap>)
      @init
      @step_a
      @step_b
      %more = @more
      %success = u32.eq(%eend, 0:u32<wrap>)
      %go = bool.and(%success, %more)
      yield (continue = %go, next_ea = %eend, next_rha = %rhend, next_pra = %prend,
        next_ixb = %freeb, next_whb = %ticketb, next_pwb = %pendingb, next_oya = %outa, next_wa = %wend)
    }
    ; Drain both tickets even on cancellation. A speculative read cannot
    ; supersede an earlier error or publish another block.
    (%unused, %er, %sxa9, %w10) = io.read_wait<RA -> IA>(%rh9, %xa, %pr9, %w9)
    (%last, %ew, %syb9, %w11) = io.write_wait<WB -> OB>(%wh9, %yb, %pw9, %w10)
    %ok = u32.eq(%err, 0:u32<wrap>)
    %wrote = u32.eq(%ew, 0:u32<wrap>)
    %tail = select(%wrote, %er, %ew)
    %code = select(%ok, %tail, %err)
    %w12 = region.escape(IA -> world, %sxa9, %w11)
    %w13 = region.escape(IB -> world, %sx9, %w12)
    %w14 = region.escape(OA -> world, %sy9, %w13)
    %w15 = region.escape(OB -> world, %syb9, %w14)
    yield (%code, %w15)
