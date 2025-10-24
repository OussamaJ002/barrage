#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

void init(int N, double dx, double *x, double *h, double *hu, int iCPU, int NCPU) {
    int i, i1, i2;
    int r;
    int Np;
    Np = N / NCPU; // nombre de points par CPU
    r  = N % NCPU; // reste de cette division
    // Déterminer la plage de travail pour chaque CPU
    if (iCPU < r) {
        Np += 1; // Les 'r' premiers CPUs ont un point supplémentaire
        i1 = iCPU * Np; // Début de la plage pour ce CPU
    } else {
        i1 = iCPU * Np; // Début ajusté après les 'r' premiers
    }
    i2 = i1 + Np - 1; // Fin de la plage pour ce CPU
    // Initialiser les tableaux pour ce CPU
    for (i = i1; i <= i2; i++) {
        x[i] = ((double)i + 0.5) * dx; // espace
        if (x[i] < 0.5)
            h[i] = 10.0;  // hauteur : discontinue en x=0.5
        else
            h[i] = 1.0;   
        hu[i] = 0.0; // vitesse nulle partout => hu = 0 !
    }
}

// integration connaissant les flux
// f_h et f_hu
// Vol. finis : u[i]^(n+1) = u[i]^n + dt( F[i+1/2] - F[i-1/2] )
void integre(int N, double dt, double dx, double *h, double *hu, double *fh, double *fu, int iCPU, int NCPU, int erreur) {
    MPI_Status statut;
    double tmp_h = 0.0, tmp_hu = 0.0; // Temporary variables for boundary values
    int dest, source;
    int i, i1, i2;
    int r;
    int Np;
    Np = N / NCPU;
    r = N % NCPU;

    // Calculate local subdomain indices
    if (iCPU < r) {
        Np += 1;
        i1 = iCPU * Np;
    } else {
        i1 = iCPU * Np;
    }
    i2 = i1 + Np - 1;

    // Determine neighbors (circular topology)
    dest = (iCPU - 1 + NCPU) % NCPU; // Left neighbor
    source = (iCPU + 1) % NCPU;      // Right neighbor

    // Exchange boundary values
    if (iCPU == 0) {
        // Process 0 has no left neighbor, so it only sends to the right neighbor
        MPI_Send(&fh[i2], 1, MPI_DOUBLE, source, 400 + source, MPI_COMM_WORLD);
        MPI_Send(&fu[i2], 1, MPI_DOUBLE, source, 500 + source, MPI_COMM_WORLD);
    } else if (iCPU == NCPU - 1) {
        // Last process has no right neighbor, so it only receives from the left neighbor
        MPI_Recv(&tmp_h, 1, MPI_DOUBLE, dest, 400 + iCPU, MPI_COMM_WORLD, &statut);
        MPI_Recv(&tmp_hu, 1, MPI_DOUBLE, dest, 500 + iCPU, MPI_COMM_WORLD, &statut);
    } else {
        // For other processes, exchange with both neighbors
        if (iCPU % 2 == 0) {
            // Even-ranked processes send first, then receive
            MPI_Send(&fh[i2], 1, MPI_DOUBLE, source, 400 + source, MPI_COMM_WORLD);
            MPI_Recv(&tmp_h, 1, MPI_DOUBLE, dest, 400 + iCPU, MPI_COMM_WORLD, &statut);
            MPI_Send(&fu[i2], 1, MPI_DOUBLE, source, 500 + source, MPI_COMM_WORLD);
            MPI_Recv(&tmp_hu, 1, MPI_DOUBLE, dest, 500 + iCPU, MPI_COMM_WORLD, &statut);
        } else {
            // Odd-ranked processes receive first, then send
            MPI_Recv(&tmp_h, 1, MPI_DOUBLE, dest, 400 + iCPU, MPI_COMM_WORLD, &statut);
            MPI_Send(&fh[i2], 1, MPI_DOUBLE, source, 400 + source, MPI_COMM_WORLD);
            MPI_Recv(&tmp_hu, 1, MPI_DOUBLE, dest, 500 + iCPU, MPI_COMM_WORLD, &statut);
            MPI_Send(&fu[i2], 1, MPI_DOUBLE, source, 500 + source, MPI_COMM_WORLD);
        }
    }

    // Update internal points (i1 + 1 to i2 - 1)
    for (i = i1 + 1; i <= i2 - 1; i++) {
        h[i] -= dt * (fh[i] - fh[i - 1]) / dx;
        hu[i] -= dt * (fu[i] - fu[i - 1]) / dx;
    }

    // Update left boundary (if not the first process)
    if (iCPU != 0) {
        h[i1] -= dt * (fh[i1] - tmp_h) / dx;  // Use tmp_h for fh[i1 - 1]
        hu[i1] -= dt * (fu[i1] - tmp_hu) / dx; // Use tmp_hu for fu[i1 - 1]
    }

    // Update right boundary (if not the last process)
    if (iCPU != NCPU - 1) {
        h[i2] -= dt * (fh[i2] - fh[i2 - 1]) / dx;
        hu[i2] -= dt * (fu[i2] - fu[i2 - 1]) / dx;
    }

    // Apply global boundary conditions
    if (iCPU == 0) {
        h[0] = h[1];         // Free surface at the left boundary
        hu[0] = hu[1];
    }
    if (iCPU == NCPU - 1) {
        h[N - 1] = h[N - 2]; // Wall at the right boundary
        hu[N - 1] = -hu[N - 2];
    }
}

// Calcul des flux
// Schema HLL : flux solution au travers des surface
// => resolution d'un probleme de riemann au travers de chaque surface
double Flux(int N, double *h, double *hu, double *fh, double *fu, int iCPU, int NCPU, int erreur) {
    MPI_Status statut;
    int i, i1, i2;
    double tmp, tmp2;
    int source, dest, r, Np;
    double hg, hd, hug, hud, ug, ud, cg, cd, c1, c2;

    // Décomposition du domaine
    Np = N / NCPU;
    r = N % NCPU;
    if (iCPU < r) {
        Np += 1;
        i1 = iCPU * Np;
    } else {
        i1 = iCPU * Np;
    }
    i2 = i1 + Np - 1;

    // Calcul des voisins
    dest = (iCPU - 1 + NCPU) % NCPU;
    source = (iCPU + 1) % NCPU;

    // Échange des valeurs aux frontières
    if (iCPU == 0) {
        MPI_Recv(&tmp, 1, MPI_DOUBLE, source, 100 + iCPU, MPI_COMM_WORLD, &statut);
        MPI_Recv(&tmp2, 1, MPI_DOUBLE, source, 300 + iCPU, MPI_COMM_WORLD, &statut);
    } else if (iCPU == NCPU - 1) {
        MPI_Send(&h[i1], 1, MPI_DOUBLE, dest, 100 + dest, MPI_COMM_WORLD);
        MPI_Send(&hu[i1], 1, MPI_DOUBLE, dest, 300 + dest, MPI_COMM_WORLD);
    } else if (iCPU % 2 == 0) {
        MPI_Send(&h[i1], 1, MPI_DOUBLE, dest, 100 + dest, MPI_COMM_WORLD);
        MPI_Recv(&tmp, 1, MPI_DOUBLE, source, 100 + iCPU, MPI_COMM_WORLD, &statut);
        MPI_Send(&hu[i1], 1, MPI_DOUBLE, dest, 300 + dest, MPI_COMM_WORLD);
        MPI_Recv(&tmp2, 1, MPI_DOUBLE, source, 300 + iCPU, MPI_COMM_WORLD, &statut);
    } else {
        MPI_Recv(&tmp, 1, MPI_DOUBLE, source, 100 + iCPU, MPI_COMM_WORLD, &statut);
        MPI_Send(&h[i1], 1, MPI_DOUBLE, dest, 100 + dest, MPI_COMM_WORLD);
        MPI_Recv(&tmp2, 1, MPI_DOUBLE, source, 300 + iCPU, MPI_COMM_WORLD, &statut);
        MPI_Send(&hu[i1], 1, MPI_DOUBLE, dest, 300 + dest, MPI_COMM_WORLD);
    }

    double g = 9.81, cmax = 0.0;

    // Calcul des flux internes
    for (i = i1; i <= i2; i++) {
        if (i >= N - 1) continue; // Évite le débordement

        // Use tmp and tmp2 for the boundary between subdomains
        if (i == i2 && iCPU != NCPU - 1) {
            hg = h[i];
            hd = tmp;       // Use tmp for h at the boundary
            ug = hu[i] / hg;
            ud = tmp2 / hd; // Use tmp2 for hu at the boundary
        } else {
            hg = h[i];
            hd = h[i + 1];
            ug = hu[i] / hg;
            ud = hu[i + 1] / hd;
        }

        cg = sqrt(g * hg);
        cd = sqrt(g * hd);
        c1 = fmin(ug - cg, ud - cd);
        c2 = fmax(ug + cg, ud + cd);

        if (c1 >= 0.0) {
            fh[i] = hg * ug;
            fu[i] = hg * ug * ug + 0.5 * g * hg * hg;
        } else if (c2 <= 0.0) {
            fh[i] = hd * ud;
            fu[i] = hd * ud * ud + 0.5 * g * hd * hd;
        } else {
            fh[i] = (c2 * hg * ug - c1 * hd * ud) / (c2 - c1) + c1 * c2 * (hd - hg) / (c2 - c1);
            fu[i] = (c2 * (hg * ug * ug + 0.5 * g * hg * hg) - c1 * (hd * ud * ud + 0.5 * g * hd * hd)) / (c2 - c1) + c1 * c2 * (hd * ud - hg * ug) / (c2 - c1);
        }
        cmax = fmax(cmax, fmax(fabs(c1), fabs(c2)));
    }

    // Réduction MPI pour le cmax global
    double global_cmax;
    MPI_Allreduce(&cmax, &global_cmax, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    return global_cmax;
}

void ecrit(int N, FILE *fichier, double *x, double *h, double *hu, int iCPU, int NCPU) {
    int i, i1, i2;
    int Np;
    int r;
    Np = N / NCPU; // nombre de points par CPU
    r  = N % NCPU; // reste de cette division

    // Déterminer la plage de travail pour chaque CPU
    if (iCPU < r) {
        Np += 1; // Les 'r' premiers CPUs ont un point supplémentaire
        i1 = iCPU * Np; // Début de la plage pour ce CPU
    } else {
        i1 = iCPU * Np; // Début ajusté après les 'r' premiers
    }
    i2 = i1 + Np - 1; // Fin de la plage pour ce CPU

    MPI_Barrier(MPI_COMM_WORLD);  // Assurer que tous les CPU sont synchronisés ici

    if (iCPU == 0) {
        // Écrire les données pour CPU 0 en premier
        for (i = i1; i <= i2; i++) {
            fprintf(fichier, "%lf %lf %lf\n", x[i], h[i], hu[i] / h[i]);
        }
        
        // Ensuite, récupérer les données des autres CPU et les écrire de manière séquentielle
        for (int j = 1; j < NCPU; j++) {
            // Recevoir les données de chaque CPU (j)
            int i1_recv, i2_recv, Np_recv;
            Np_recv = N / NCPU;
            if (j < r) Np_recv++; // Si le processeur j a un point supplémentaire
            i1_recv = j * (N / NCPU) + (j < r ? j : r); // Ajuster l'index de départ pour chaque CPU
            i2_recv = i1_recv + Np_recv - 1;

            // Recevoir les données pour x, h, hu
            MPI_Recv(x + i1_recv, Np_recv, MPI_DOUBLE, j, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(h + i1_recv, Np_recv, MPI_DOUBLE, j, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(hu + i1_recv, Np_recv, MPI_DOUBLE, j, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            
            // Écrire les données reçues pour CPU j
            for (i = i1_recv; i <= i2_recv; i++) {
                fprintf(fichier, "%lf %lf %lf\n", x[i], h[i], hu[i] / h[i]);
            }
        }
    } else {
        // Les autres CPU envoient leurs données au CPU 0
        MPI_Send(x + i1, Np, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
        MPI_Send(h + i1, Np, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
        MPI_Send(hu + i1, Np, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
    }
}

int main(int argc, char *argv[]) {
    int N, Nt, it, r;
    int NCPU, iCPU, erreur;
    double dx, dt, cm, cm_max;
    double *x, *h, *hu, *fh, *fu;
    FILE *fparam, *finit, *fres, *ftest;
    MPI_Status statut;
    dx = 1.0/(double) (N);
    dt = 0.00000001;

    // Initialisation de MPI
    erreur = MPI_Init(&argc, &argv);

    MPI_Comm_size(MPI_COMM_WORLD, &NCPU);
    MPI_Comm_rank(MPI_COMM_WORLD, &iCPU);

    // Ouverture des fichiers
    fparam = fopen("param.dat", "r");
    finit = fopen("initial.dat", "w");
    fres = fopen("finale.dat", "w");

    // Lecture des paramètres
    fscanf(fparam, "%d", &N);
    fscanf(fparam, "%d", &Nt);
    if (iCPU==0){
        printf("%d %d\n",N,Nt);
    }
    dx = 1.0 / (double)N;

    // Allocation mémoire
    x = malloc(N * sizeof(double));
    h = malloc(N * sizeof(double));
    hu = malloc(N * sizeof(double));
    fh = malloc(N * sizeof(double));
    fu = malloc(N * sizeof(double));
    
    // Initialisation des données
    init(N, dx, x, h, hu, iCPU, NCPU);

    // Écriture des conditions initiales
    ecrit(N, finit, x, h, hu, iCPU, NCPU);

    // Boucle en temps
    for (it = 1; it <= Nt; it++) {
        cm = Flux(N, h, hu, fh, fu, iCPU, NCPU, erreur); // Calcul des flux et vitesse d'onde
        dt = 0.75 * dx / cm;                                  // Calcul du pas de temps admissible
        integre(N, dt, dx, h, hu, fh, fu, iCPU, NCPU,erreur); // Intégration sur un pas de temps
    }

    // Écriture des résultats finaux
    ecrit(N, fres, x, h, hu, iCPU, NCPU);

    // Libération mémoire
    free(x);
    free(h);
    free(hu);
    free(fh);
    free(fu);

    fclose(fparam);
    fclose(finit);
    fclose(fres);

    MPI_Finalize();
    return 0;
}
