; Lo que `io_basica.ll` pide a Linux (glibc o musl).

; Ficheros abiertos para leer a los que falta decir que se leerán seguidos: `fd + 1` en el sitio
; `fd % 16`. Se dice al leer, porque abrir y cerrar no lo necesita. Solo lo toca quien lleva el
; `st<world>`.
@osir_unhinted = internal global [16 x i32] zeroinitializer, align 4

declare i32 @fcntl(i32, i32, ...)
declare i32 @getpagesize()
declare i32 @posix_fadvise(i32, i64, i64, i32)

define internal i64 @osir_page() nounwind {
  %p = call i32 @getpagesize()
  %n = zext i32 %p to i64
  ret i64 %n
}

; Con `O_DIRECT`, lo que no va alineado da `EINVAL`: se quita y se repite.
define internal i1 @osir_undirect(i32 %fd, i32 %e) nounwind {
entry:
  %inval = icmp eq i32 %e, 22
  br i1 %inval, label %ask, label %no
ask:
  %fl = call i32 (i32, i32, ...) @fcntl(i32 %fd, i32 3)
  %known = icmp sge i32 %fl, 0
  %bit = and i32 %fl, $O_DIRECT
  %set = icmp ne i32 %bit, 0
  %direct = and i1 %known, %set
  br i1 %direct, label %clear, label %no
clear:
  %rest = xor i32 %fl, $O_DIRECT
  %r = call i32 (i32, i32, ...) @fcntl(i32 %fd, i32 4, i32 %rest)
  %ok = icmp eq i32 %r, 0
  ret i1 %ok
no:
  ret i1 false
}

define internal ptr @osir_unhinted_at(i32 %fd) nounwind {
  %k = and i32 %fd, 15
  %i = zext i32 %k to i64
  %p = getelementptr inbounds [16 x i32], ptr @osir_unhinted, i64 0, i64 %i
  ret ptr %p
}

define internal void @osir_opened(i32 %fd, i32 %flags) nounwind {
entry:
  %reads = icmp eq i32 %flags, 0
  br i1 %reads, label %note, label %done
note:
  %p = call ptr @osir_unhinted_at(i32 %fd)
  %old = load i32, ptr %p, align 4
  %mine = add i32 %fd, 1
  %free = icmp eq i32 %old, 0
  %same = icmp eq i32 %old, %mine
  %quiet = or i1 %free, %same
  br i1 %quiet, label %put, label %other
other:
  ; El sitio era de otro fichero que aún no se ha leído: se queda con su pista.
  %ofd = sub i32 %old, 1
  call i32 @posix_fadvise(i32 %ofd, i64 0, i64 0, i32 2)
  br label %put
put:
  store i32 %mine, ptr %p, align 4
  br label %done
done:
  ret void
}

define internal void @osir_closed(i32 %fd) nounwind {
entry:
  %p = call ptr @osir_unhinted_at(i32 %fd)
  %old = load i32, ptr %p, align 4
  %mine = add i32 %fd, 1
  %same = icmp eq i32 %old, %mine
  br i1 %same, label %drop, label %done
drop:
  store i32 0, ptr %p, align 4
  br label %done
done:
  ret void
}

define internal void @osir_hint(i32 %fd, i1 %now) nounwind {
entry:
  br i1 %now, label %look, label %done
look:
  %p = call ptr @osir_unhinted_at(i32 %fd)
  %old = load i32, ptr %p, align 4
  %mine = add i32 %fd, 1
  %same = icmp eq i32 %old, %mine
  %valid = icmp sge i32 %fd, 0
  %due = and i1 %same, %valid
  br i1 %due, label %tell, label %done
tell:
  store i32 0, ptr %p, align 4
  call i32 @posix_fadvise(i32 %fd, i64 0, i64 0, i32 2)
  br label %done
done:
  ret void
}
