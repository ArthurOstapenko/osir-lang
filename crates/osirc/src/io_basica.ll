; La E/S básica de `osirc build-exe` (spec/io.md §1): lo mismo que `runtime/osir_io.c`, pero
; escrito por el compilador y sobre la biblioteca del sistema, sin nada más que enlazar. Los
; nombres `$...` son constantes de cada sistema (`sin_c.rs`), y lo que cambia de uno a otro está
; en `io_macos.ll` e `io_linux.ll`: `osir_page`, `osir_direct`, `osir_undirect`, `osir_opened`,
; `osir_closed` y `osir_hint`.

declare ptr @$ERRNO_FN()
declare i32 @open(ptr, i32, ...)
declare i32 @close(i32)
declare i64 @lseek(i32, i64, i32)
declare i64 @read(i32, ptr, i64)
declare i64 @pread(i32, ptr, i64, i64)
declare i64 @write(i32, ptr, i64)
declare i32 @poll(ptr, i64, i32)
declare i32 @isatty(i32)
declare i64 @strlen(ptr)
declare i32 @posix_memalign(ptr, i64, i64)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
declare i64 @llvm.umin.i64(i64, i64)

define internal i32 @osir_errno() nounwind {
  %p = call ptr @$ERRNO_FN()
  %e = load i32, ptr %p, align 4
  ret i32 %e
}

; Con `EINTR` se repite, y con `EAGAIN` también, tras esperar a que se pueda seguir.
define internal i1 @osir_retry(i32 %fd, i32 %e, i16 %what) nounwind {
entry:
  %set = alloca { i32, i16, i16 }, align 4
  %intr = icmp eq i32 %e, 4
  br i1 %intr, label %yes, label %other
other:
  %again = icmp eq i32 %e, $EAGAIN
  br i1 %again, label %wait, label %refused
refused:
  %plain = call i1 @osir_undirect(i32 %fd, i32 %e)
  ret i1 %plain
wait:
  store i32 %fd, ptr %set, align 4
  %whatp = getelementptr inbounds { i32, i16, i16 }, ptr %set, i32 0, i32 1
  store i16 %what, ptr %whatp, align 4
  %gotp = getelementptr inbounds { i32, i16, i16 }, ptr %set, i32 0, i32 2
  store i16 0, ptr %gotp, align 2
  %r = call i32 @poll(ptr %set, i64 1, i32 -1)
  %ready = icmp sge i32 %r, 0
  br i1 %ready, label %yes, label %failed
failed:
  %e2 = call i32 @osir_errno()
  %intr2 = icmp eq i32 %e2, 4
  ret i1 %intr2
yes:
  ret i1 true
}

define internal ptr @osir_io_alloc(i64 %bytes) nounwind {
entry:
  %out = alloca ptr, align 8
  %some = icmp sgt i64 %bytes, 0
  %n = select i1 %some, i64 %bytes, i64 1
  %page = call i64 @osir_page()
  %r = call i32 @posix_memalign(ptr %out, i64 %page, i64 %n)
  %ok = icmp eq i32 %r, 0
  br i1 %ok, label %clear, label %none
clear:
  %p = load ptr, ptr %out, align 8
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 %n, i1 false)
  ret ptr %p
none:
  ret ptr null
}

define internal i32 @osir_io_open(ptr %path, i64 %len, i32 %flags, ptr %err) nounwind {
entry:
  %name = alloca [4097 x i8], align 16
  %long = icmp ugt i64 %len, 4096
  br i1 %long, label %toolong, label %copy
toolong:
  store i32 $ENAMETOOLONG, ptr %err, align 4
  ret i32 -1
copy:
  call void @llvm.memcpy.p0.p0.i64(ptr %name, ptr %path, i64 %len, i1 false)
  %end = getelementptr inbounds i8, ptr %name, i64 %len
  store i8 0, ptr %end, align 1
  %n = call i64 @strlen(ptr %name)
  %whole = icmp eq i64 %n, %len
  br i1 %whole, label %pick, label %invalid
pick:
  switch i32 %flags, label %invalid [
    i32 0, label %go
    i32 1, label %w
    i32 2, label %rw
    i32 3, label %w
    i32 4, label %x
    i32 5, label %x
    i32 6, label %r
  ]
r:
  br label %go
w:
  br label %go
rw:
  br label %go
x:
  br label %go
invalid:
  store i32 22, ptr %err, align 4
  ret i32 -1
go:
  %plain = phi i32 [ $O_READ, %pick ], [ $O_READ, %r ], [ $O_WRITE, %w ], [ $O_BOTH, %rw ], [ $O_NEW, %x ]
  %direct3 = icmp eq i32 %flags, 3
  %direct5 = icmp uge i32 %flags, 5
  %direct = or i1 %direct3, %direct5
  %extra = select i1 %direct, i32 $O_DIRECT, i32 0
  %first = or i32 %plain, %extra
  br label %try
try:
  %of = phi i32 [ %first, %go ], [ %of, %failed ], [ %plain, %refused ]
  %fd = call i32 (ptr, i32, ...) @open(ptr %name, i32 %of, i32 420)
  %ok = icmp sge i32 %fd, 0
  br i1 %ok, label %opened, label %failed
failed:
  %e = call i32 @osir_errno()
  %intr = icmp eq i32 %e, 4
  br i1 %intr, label %try, label %refused
refused:
  ; Un sistema de ficheros que no admite leer o escribir sin caché da `EINVAL`: se abre sin eso.
  %inval = icmp eq i32 %e, 22
  %had = icmp ne i32 %of, %plain
  %again = and i1 %inval, %had
  br i1 %again, label %try, label %bad
bad:
  store i32 %e, ptr %err, align 4
  ret i32 -1
opened:
  store i32 0, ptr %err, align 4
  call void @osir_opened(i32 %fd, i32 %flags)
  ret i32 %fd
}

; El final del fichero, sin mover la posición. Una tubería da `ESPIPE`.
define internal i64 @osir_io_size(i32 %fd, ptr %err) nounwind {
entry:
  %at = call i64 @lseek(i32 %fd, i64 0, i32 1)
  %has = icmp sge i64 %at, 0
  br i1 %has, label %last, label %bad
last:
  %end = call i64 @lseek(i32 %fd, i64 0, i32 2)
  %ok = icmp sge i64 %end, 0
  br i1 %ok, label %back, label %bad
back:
  call i64 @lseek(i32 %fd, i64 %at, i32 0)
  store i32 0, ptr %err, align 4
  ret i64 %end
bad:
  %e = call i32 @osir_errno()
  store i32 %e, ptr %err, align 4
  ret i64 0
}

define internal i32 @osir_io_close(i32 %fd) nounwind {
entry:
  %std = icmp ult i32 %fd, 3
  br i1 %std, label %ok, label %go
go:
  call void @osir_closed(i32 %fd)
  %r = call i32 @close(i32 %fd)
  %good = icmp sge i32 %r, 0
  br i1 %good, label %ok, label %bad
ok:
  ret i32 0
bad:
  %e = call i32 @osir_errno()
  ret i32 %e
}

define internal i64 @osir_io_write(i32 %fd, ptr %buf, i64 %len, ptr %err) nounwind {
entry:
  br label %top
top:
  %done = phi i64 [ 0, %entry ], [ %done, %failed ], [ %next, %wrote ]
  %left = sub i64 %len, %done
  %any = icmp ne i64 %left, 0
  br i1 %any, label %go, label %ok
go:
  %part = call i64 @llvm.umin.i64(i64 %left, i64 1073741824)
  %p = getelementptr inbounds i8, ptr %buf, i64 %done
  %n = call i64 @write(i32 %fd, ptr %p, i64 %part)
  %good = icmp sge i64 %n, 0
  br i1 %good, label %wrote, label %failed
wrote:
  %next = add i64 %done, %n
  br label %top
failed:
  %e = call i32 @osir_errno()
  %more = call i1 @osir_retry(i32 %fd, i32 %e, i16 4)
  br i1 %more, label %top, label %bad
ok:
  store i32 0, ptr %err, align 4
  ret i64 %done
bad:
  store i32 %e, ptr %err, align 4
  ret i64 %done
}

; Solo `pread`: la llaman a la vez los trabajadores de `io.stream`.
define internal i64 @osir_io_read_at(i32 %fd, ptr %buf, i64 %len, i64 %off, ptr %err) nounwind {
entry:
  br label %top
top:
  %done = phi i64 [ 0, %entry ], [ %done, %failed ], [ %next, %got ]
  %left = sub i64 %len, %done
  %any = icmp ne i64 %left, 0
  br i1 %any, label %go, label %ok
go:
  %part = call i64 @llvm.umin.i64(i64 %left, i64 1073741824)
  %p = getelementptr inbounds i8, ptr %buf, i64 %done
  %at = add i64 %off, %done
  %n = call i64 @pread(i32 %fd, ptr %p, i64 %part, i64 %at)
  %good = icmp sge i64 %n, 0
  br i1 %good, label %read, label %failed
read:
  %last = icmp eq i64 %n, 0
  br i1 %last, label %ok, label %got
got:
  %next = add i64 %done, %n
  br label %top
failed:
  %e = call i32 @osir_errno()
  %intr = icmp eq i32 %e, 4
  br i1 %intr, label %top, label %bad
ok:
  store i32 0, ptr %err, align 4
  ret i64 %done
bad:
  store i32 %e, ptr %err, align 4
  ret i64 %done
}

define internal i64 @osir_io_read(i32 %fd, ptr %buf, i64 %off, i64 %len, ptr %err) nounwind {
  %large = icmp ugt i64 %len, 131072
  call void @osir_hint(i32 %fd, i1 %large)
  %n = call i64 @osir_read_all(i32 %fd, ptr %buf, i64 %off, i64 %len, ptr %err)
  %some = icmp ne i64 %len, 0
  %all = icmp eq i64 %n, %len
  %full = and i1 %some, %all
  call void @osir_hint(i32 %fd, i1 %full)
  ret i64 %n
}

; Una tubería o un terminal no tienen posición: se leen seguidos.
define internal i64 @osir_read_all(i32 %fd, ptr %buf, i64 %off, i64 %len, ptr %err) nounwind {
start:
  br label %entry
entry:
  %before = phi i64 [ 0, %start ], [ %n0, %refused ]
  %p0 = getelementptr inbounds i8, ptr %buf, i64 %before
  %len0 = sub i64 %len, %before
  %off0 = add i64 %off, %before
  %got0 = call i64 @osir_io_read_at(i32 %fd, ptr %p0, i64 %len0, i64 %off0, ptr %err)
  %n0 = add i64 %before, %got0
  %e0 = load i32, ptr %err, align 4
  switch i32 %e0, label %refused [
    i32 0, label %placed
    i32 29, label %top
    i32 6, label %tty
  ]
refused:
  %plain = call i1 @osir_undirect(i32 %fd, i32 %e0)
  br i1 %plain, label %entry, label %placed
placed:
  ret i64 %n0
tty:
  %t = call i32 @isatty(i32 %fd)
  %is = icmp ne i32 %t, 0
  br i1 %is, label %top, label %placed
top:
  %done = phi i64 [ %n0, %entry ], [ %n0, %tty ], [ %done, %failed ], [ %next, %got ]
  %left = sub i64 %len, %done
  %any = icmp ne i64 %left, 0
  br i1 %any, label %go, label %ok
go:
  %part = call i64 @llvm.umin.i64(i64 %left, i64 1073741824)
  %p = getelementptr inbounds i8, ptr %buf, i64 %done
  %n = call i64 @read(i32 %fd, ptr %p, i64 %part)
  %good = icmp sge i64 %n, 0
  br i1 %good, label %read, label %failed
read:
  %last = icmp eq i64 %n, 0
  br i1 %last, label %ok, label %got
got:
  %next = add i64 %done, %n
  br label %top
failed:
  %e = call i32 @osir_errno()
  %more = call i1 @osir_retry(i32 %fd, i32 %e, i16 1)
  br i1 %more, label %top, label %bad
ok:
  store i32 0, ptr %err, align 4
  ret i64 %done
bad:
  store i32 %e, ptr %err, align 4
  ret i64 %done
}

; Los argumentos, seguidos y sin el cero final, y dónde empieza cada uno y acaba el último.
define i32 @main(i32 %argc, ptr %argv) nounwind {
entry:
  %n = zext i32 %argc to i64
  %n1 = add i64 %n, 1
  %idx = call ptr @calloc(i64 %n1, i64 8)
  %idxok = icmp ne ptr %idx, null
  br i1 %idxok, label %count, label %nomem
count:
  %i = phi i64 [ 0, %entry ], [ %i1, %counted ]
  %total = phi i64 [ 0, %entry ], [ %total1, %counted ]
  %atp = getelementptr inbounds i64, ptr %idx, i64 %i
  store i64 %total, ptr %atp, align 8
  %more = icmp ult i64 %i, %n
  br i1 %more, label %counted, label %join
counted:
  %ap = getelementptr inbounds ptr, ptr %argv, i64 %i
  %a = load ptr, ptr %ap, align 8
  %len = call i64 @strlen(ptr %a)
  %total1 = add i64 %total, %len
  %i1 = add i64 %i, 1
  br label %count
join:
  %room = add i64 %total, 1
  %flat = call ptr @calloc(i64 %room, i64 1)
  %flatok = icmp ne ptr %flat, null
  br i1 %flatok, label %copy, label %nomem
copy:
  %j = phi i64 [ 0, %join ], [ %j1, %copied ]
  %left = icmp ult i64 %j, %n
  br i1 %left, label %copied, label %run
copied:
  %fromp = getelementptr inbounds ptr, ptr %argv, i64 %j
  %from = load ptr, ptr %fromp, align 8
  %startp = getelementptr inbounds i64, ptr %idx, i64 %j
  %start = load i64, ptr %startp, align 8
  %j1 = add i64 %j, 1
  %stopp = getelementptr inbounds i64, ptr %idx, i64 %j1
  %stop = load i64, ptr %stopp, align 8
  %size = sub i64 %stop, %start
  %to = getelementptr inbounds i8, ptr %flat, i64 %start
  call void @llvm.memcpy.p0.p0.i64(ptr %to, ptr %from, i64 %size, i1 false)
  br label %copy
run:
  %code = call i32 @osir_main(ptr %flat, i64 %total, ptr %idx, i64 %n1)
  %big = icmp ugt i32 %code, 255
  %out = select i1 %big, i32 255, i32 %code
  ret i32 %out
nomem:
  ret i32 70
}
