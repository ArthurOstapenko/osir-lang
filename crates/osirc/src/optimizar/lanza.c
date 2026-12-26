// Ejecuta un programa y apunta en un fichero su memoria máxima, en KiB: lanza FICHERO PROGRAMA ARG...
//
// En Linux, un proceso nuevo hereda como memoria máxima la de quien lo lanza. Lanzado por osirc, un
// programa pequeño parecería ocupar lo que osirc. Lanzado por este, como mucho un mega.
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int n, char **v) {
    if (n < 3) return 126;
    pid_t p = fork();
    if (p < 0) return 126;
    if (!p) {
        execvp(v[2], v + 2);
        dprintf(2, "%s: %s\n", v[2], strerror(errno));
        _exit(127);
    }
    int st = 0;
    struct rusage u = {0};
    while (wait4(p, &st, 0, &u) < 0)
        if (errno != EINTR) return 126;
    FILE *f = fopen(v[1], "w");
    if (!f) return 126;
    fprintf(f, "%ld\n", u.ru_maxrss);
    if (fclose(f)) return 126;
    if (WIFSIGNALED(st)) {
        // Acabar igual que él, sin dejar otro volcado.
        struct rlimit nada = {0, 0};
        setrlimit(RLIMIT_CORE, &nada);
        signal(WTERMSIG(st), SIG_DFL);
        raise(WTERMSIG(st));
    }
    return WEXITSTATUS(st);
}
