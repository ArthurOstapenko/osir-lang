; Lo que `io_basica.ll` pide a macOS.

declare i32 @fcntl(i32, i32, ...)

define internal i64 @osir_page() nounwind {
  ret i64 16384
}

; `F_NOCACHE` no se pide al abrir ni rechaza ninguna escritura.
define internal i1 @osir_undirect(i32 %fd, i32 %e) nounwind {
  ret i1 false
}

define internal void @osir_opened(i32 %fd, i32 %flags) nounwind {
entry:
  %direct3 = icmp eq i32 %flags, 3
  %direct5 = icmp uge i32 %flags, 5
  %direct = or i1 %direct3, %direct5
  br i1 %direct, label %uncached, label %done
uncached:
  call i32 (i32, i32, ...) @fcntl(i32 %fd, i32 48, i32 1)
  br label %done
done:
  ret void
}

define internal void @osir_closed(i32 %fd) nounwind {
  ret void
}

define internal void @osir_hint(i32 %fd, i1 %now) nounwind {
  ret void
}
