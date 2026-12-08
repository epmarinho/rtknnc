/**@<io-stuff.c>**/

#include <stdio.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

#include <constants.h>
#include <macros.h>
#include <octree.h>
#include <k-nn.h>

int
skipspaces(FILE * input)
{
  int             c;
  while (isspace(c = getc(input)));
  /*
   * check eof *
   */
  if (c == -1)
    return -1;
  ungetc(c, input);
  return 0;
}

int
getdata(int n, FILE * input)
{
  int             j,
  i;
  for (Mtot = i = 0; 1; i++) {
    int             c;

    if ( n > 0 && i == n ) return n;

    skipspaces(input);
    c = fscanf(input, "%le", &mass[i]);
    Mtot += mass[i];

    for (j = 0; j < DIM; j++) {
      skipspaces(input);
      c = fscanf(input, "%le", &x[i][j]);
    }
    /*
     * seek eol *
     */
    while ((c = getc(input)) != '\n') {
        if (c == EOF) {
            fprintf(stderr, "premature EOF seen after %d particles\n", i + 1);
            return i + 1;
        }
    }

    if (skipspaces(input))
      return i + 1;
  }
}

double received[NMAX];

#ifdef _SHOW_LEADERSHIP_MAP_
#   define MAPSCALE 256
#   define NBSCALE .03125*.03125

void knn_leadership_connect(int myID, int myleader, FILE * output)
{
    int i = myID - 1, p = myleader - 1;
    fprintf(output,
        "\t%i [width=\"%g\", height=\"%g\", pos=\"%g,%g\"];\n",
        myID, NBSCALE*KNN[i].radius, NBSCALE*KNN[i].radius,
        /** place start vertex coordinate: **/
        MAPSCALE * (2 + x[i][0]), MAPSCALE * (2 + x[i][1]));
    fprintf(output,
        "\t%i [width=\"%g\", height=\"%g\", pos=\"%g,%g\"];\n",
        myleader, NBSCALE*KNN[p].radius, NBSCALE*KNN[p].radius,
        /** place end vertex coordinate: **/
        MAPSCALE * (2 + x[p][0]), MAPSCALE * (2 + x[p][1]));
#   ifdef _SHOW_EDGE_LABEL_
    fprintf(output, "\tedge [label=\"%2.2g\"];\n", KNN[i].myvote);
#   endif
    fprintf(output, "\t%i -> %i;\n", myID, myleader);
}

void knn_leadership_map_header(size_t n, size_t K, FILE * output)
{
    fprintf(output, "digraph k_NN_leadership {\n");
    fprintf(output, "\tgraph [charset=latin1, overlap_scaling=3, pack=90, label=\"k-NN leadership map for n=%i and k=%i\"];\n",n,K);
    fprintf(output, "\tnode [fontsize=\"7\", shape=circle, label=\"\\N\", width=\"0.001\", height=\"0.001\", margin=\"0.001\"];\n");
    fprintf(output, "\tgraph[bb=\"0,0,768,768\"];\n");
}
#endif

#ifdef _SHOW_INFORMANT_MAP_
#   define MAPSCALE 256
#   define NBSCALE .03125*.03125

void knn_informant_connect(int myID, int pID, FILE * output)
{
    int i = myID - 1, p = pID - 1;
    fprintf(output,
        "\t%i [width=\"%g\", height=\"%g\", pos=\"%g,%g\"];\n",
        myID, NBSCALE*KNN[i].radius, NBSCALE*KNN[i].radius,
        /** place start vertex coordinate: **/
        MAPSCALE * (2 + x[i][0]), MAPSCALE * (2 + x[i][1]));
    fprintf(output,
        "\t%i [width=\"%g\", height=\"%g\", pos=\"%g,%g\"];\n",
        pID, NBSCALE*KNN[p].radius, NBSCALE*KNN[p].radius,
        /** place end vertex coordinate: **/
        MAPSCALE * (2 + x[p][0]), MAPSCALE * (2 + x[p][1]));
    /** draw the directed edge **/
    fprintf(output, "\t%i -> %i;\n", myID, pID);
}

void knn_informant_map_header(size_t n, size_t K, FILE * output)
{
    fprintf(output,
        "digraph k_NN_informant {\n");
    fprintf(output,
        "\tgraph [charset=latin1, overlap_scaling=3, pack=90, label=\"k-NN informant map for n=%i and k=%i\"];\n",
            n, K);
    fprintf(output,
        "\tnode [fontsize=\"7\", shape=circle, label=\"\\N\", width=\"0.001\", height=\"0.001\", margin=\"0.001\"];\n");
    fprintf(output,
        "\tgraph[bb=\"0,0,768,768\"];\n");
}
#endif

#ifdef _K_NN_MAP_
#   define MAPSCALE 256
#   define NBSCALE .03125*.03125

void knn_map_connect(int myID, int pID, FILE * output)
{
    int i = myID - 1, p = pID - 1;
    fprintf(output, "\t%i [width=\"%g\", height=\"%g\", pos=\"%g,%g\"];\n",
            myID, NBSCALE*KNN[i].radius, NBSCALE*KNN[i].radius,
            /** place start vertex coordinate: **/
            MAPSCALE * (2 + x[i][0]), MAPSCALE * (2 + x[i][1]));
    fprintf(output, "\t%i [width=\"%g\", height=\"%g\", pos=\"%g,%g\"];\n",
            pID, NBSCALE*KNN[p].radius, NBSCALE*KNN[p].radius,
            /** place end vertex coordinate: **/
            MAPSCALE * (2 + x[p][0]), MAPSCALE * (2 + x[p][1]));
#   ifdef _SHOW_EDGE_LABEL_
    fprintf(output, "\tedge [label=\"%2.2g\"];\n", KNN[i].d[p]);
#   endif
    fprintf(output, "\t%i -> %i;\n", myID, pID);
}

void knn_map_header(size_t n, size_t K, FILE * output)
{
    fprintf(output, "digraph k_NN {\n");
    fprintf(output, "\tgraph [charset=latin1, overlap_scaling=3, pack=90, label=\"k-NN connection map for n=%i and k=%i\"];\n",
            n, K);
    fprintf(output, "\tnode [fontsize=\"7\", shape=circle, label=\"\\N\", width=\"0.001\", height=\"0.001\", margin=\"0.001\"];\n");
    fprintf(output, "\tgraph[bb=\"0,0,768,768\"];\n");
}
#endif

//     int cluster[NMAX>>1][NMAX-1];

void list_leadership_cluster(int p, int myleader, int c)
{
    /** get the number of voters for p **/
    int vn = KNN[p].vn;
    /** for each voter, do **/
    for (int j = 0; j < vn; j++) {
        /** get the voter ID **/
        int voter = KNN[p].voter[j];
        /** voter cannot be null nor myleader itself **/
        if (voter == 0 || voter == myleader) continue;
        /** show up the voter's coordinates, voter ID and cluster index **/
        fprintf(stderr, "%lg\t%lg\t%d\t%d\n", x[voter - 1][0], x[voter - 1][1], voter, c);
        /** recursively backtrack the leadership graph **/
        list_leadership_cluster(voter - 1, myleader, c);
    }
}

void
show_graphs(int n, FILE * output)
{
#ifdef _K_NN_MAP_
    knn_map_header(n, K, output);
#endif

    /** for each database particle, do: **/
    for (int i = 0; i < n; i++) {
        int             myID = i + 1;

#ifdef _WRITE_LABELED_DATASET_
        fprintf(output, "%g %g %g %g %d\n", mass[i], x[i][0], x[i][1],
                x[i][2], i + 1);
#endif

        /** for each of my k nearest neighbors, do: **/
        for (int j = 0; j < KNN[i].k; j++) {

            /** NOTE: descriptor j maps the particle identified as pID, whose data index is p = pID - 1 **/
            int pID = KNN[i].list[j];
            int p = pID - 1;

            KNN[p].backward[KNN[p].m++] = myID;

#ifdef _K_NN_MAP_
            knn_map_connect(myID, pID, output);
#endif

            /** Now, I am voting my k nearest neighbors -- assuming a vote manifests a favoritism --
             *  KNN[i].myvote registers the last vote I gave to some of my k-nearest neighbors, used for debug **/
#define _SIMPLE_VOTE_
// #define _SIGMOID_VOTE_
#ifdef _SIMPLE_VOTE_
            received[p] += (KNN[i].myvote = 1);
#elif defined(_SIGMOID_VOTE_)
            received[p] += (KNN[i].myvote = 1.0 / ( 1.0 + 1.0 / exp( K * (KNN[i].radius / KNN[i].d[j]) ) ) );
#else
            /** vote strength is defined as the inverse square distance (default): **/
            received[p] += (KNN[i].myvote = KNN[i].radius / KNN[i].d[j]); // modified on Aug 10, 2022
#endif
        }
    }// end-for (int i = 0; i < n; i++)

    /**** Election simulation ****/
    /** i is the particle's index in the data set which shall elect as leader the top popular among its k nearest neighbors **/
    for (int i = 0; i < n; i++) {
        int myID = i + 1;
        int myleader/** it's an identifier -- just to remark, there is no zero-identifier **/;
        double score;
        /** choose as leader the top voted amongst the k nearest neighbors: **/
        for (int j = score = myleader = 0; j < KNN[i].k; j++) {
            int  pID = KNN[i].list[j], p = pID - 1;
            if (received[p] > score) {
                score = received[p];
                myleader = pID;
            }
        }
        /** maps the leadership function **/
        /** r is my leader index **/
        int r = myleader - 1;
        /** record my leader to be the next vertex in the leadership graph/map **/
        KNN[i].myleader = myleader;
        /** assign my leader its maximum score -- redundant with received[r] (check using kdbg) **/
        KNN[r].score = score;
        /** record my ID as the KNN[r].vn-th voter **/
        KNN[r].voter[KNN[r].vn++] = myID;
    }

#ifdef _SHOW_LEADERSHIP_GRAPH_
    /**@_SHOW_LEADERSHIP_GRAPH_:
     * This clustering method simulates a post-voting choice process to
     * nominate a local leader from the nearest neighbors. More precisely,
     * a previous voting process was carried out through the inverse of
     * the quadratic distance. Each particle cast its vote in the previous
     * stage and, in the present stage, each one has to point to the
     * k-nearest neighbor with the highest score. Thus, the graph of the
     * leadership relation is a selection on the graph of the k nearest
     * neighbors, where each non-terminal vertex points to one and only one
     * leader. The local leader is thus the particle that receives the most
     * incoming lines. Terminal leaders are the heads of the leadership
     * clusters. The more lines a leader receives, the denser the region
     * represented by the leader. The present work serves as a template
     * to a recursive approach to construct a linked data structure that
     * reproduces the k-NN leadership graph in order to list relevant
     * connection-based clusters.
     **/
    fprintf(output, "digraph k_NN_leadership {\n");
    fprintf(output, "\trankdir = LR;\n");
    fprintf(output, "\tnode [shape = circle];\n");
    for (int i = 0; i < n; i++) {
        int myID = i + 1, myleader = KNN[i].myleader, p = myleader - 1;
        double myvote = KNN[i].myvote;
        /** solve an eventual leadership deadlock: **/
        if (KNN[p].myleader == myID) {
            /** try to decide by score: **/
            if (KNN[i].score < KNN[p].score) {
                fprintf(output, "\tedge [label = %4.2f];\n", myvote);
                fprintf(output, "\t%i -> %i;\n", myID, myleader);
            } else if (KNN[i].score == KNN[p].score) {
                /** in case of score deadlock, chose the denser particle: **/
                if (KNN[p].radius < KNN[i].radius) {
                    fprintf(output, "\tedge [label = %4.2f];\n", myvote);
                    fprintf(output, "\t%i -> %i;\n", myID, myleader);
                }
            }
        } else {
            /** no deadlock: go to the usual iD -> myleader connection: **/
            fprintf(output, "\tedge [label = %4.2f];\n", myvote);
            fprintf(output, "\t%i -> %i;\n", myID, myleader);
        }
    }
#elif defined(_SHOW_LEADERSHIP_MAP_)
    int cluster_count = 0;
    knn_leadership_map_header(n, K, output);
    for (int i = 0; i < n; i++) {
        int myID = i + 1, myleader = KNN[i].myleader, p = myleader - 1;
//         double myvote = KNN[i].myvote;
        /** solve an eventual leadership deadlock: **/
        if (KNN[p].myleader == myID) {
            /** try to decide by score: **/
            if (KNN[i].score < KNN[p].score) {
                fprintf(stderr, "#leader == %d -> cluster = %d\n", myleader, ++cluster_count);
                fprintf(stderr, "%lg\t%lg\t%d\t%d\n", x[p][0], x[p][1], myleader, cluster_count);
                list_leadership_cluster(p, myleader, cluster_count);
                knn_leadership_connect(myID, myleader, output);
            } else if (KNN[i].score == KNN[p].score) {
                /** in case of score deadlock, chose the denser particle: **/
                if (KNN[p].radius < KNN[i].radius) {
                    fprintf(stderr, "#leader == %d -> cluster = %d\n", myleader, ++cluster_count);
                    fprintf(stderr, "%lg\t%lg\t%d\t%d\n", x[p][0], x[p][1], myleader, cluster_count);
                    list_leadership_cluster(p, myleader, cluster_count);
                    knn_leadership_connect(myID, myleader, output);
                } else if (KNN[p].radius == KNN[i].radius) {
                    /** now we got density deadlock -- in this case, take the smallest index as a leader **/
                    if ( p < i ) {
                        fprintf(stderr, "#leader == %d -> cluster = %d\n", myleader, ++cluster_count);
                        fprintf(stderr, "%lg\t%lg\t%d\t%d\n", x[p][0], x[p][1], myleader, cluster_count);
                        list_leadership_cluster(p, myleader, cluster_count);
                        knn_leadership_connect(myID, myleader, output);
                    }
                }
            }
        } else {
            /** no deadlock, go to the usual iD -> myleader connection: **/
            knn_leadership_connect(myID, myleader, output);
        }
    }
#endif

#ifdef _SHOW_LEADERSHIP_TREE_
    /** This is the same of the leadership digraph but now in the form of leadership tree.
        Leader is the root, whereas led nodes are children **/
    fprintf(output, "graph k_NN_tree {\n");
    fprintf(output, "\tnode [shape = circle];\n");
    for (int i = 0; i < n; i++) {
        int myID = i + 1, myleader = KNN[i].myleader, p = myleader - 1;
        if (KNN[p].myleader == myID) {
            if (KNN[i].score < KNN[p].score) {
                fprintf(output, "\t%i -- %i;\n", myleader, myID);
            } else if (KNN[i].score == KNN[p].score) {
                if (KNN[i].radius >= KNN[p].radius) {
                    fprintf(output, "\t%i -- %i;\n", myleader, myID);
                }
            }
        } else {
            fprintf(output, "\t%i -- %i;\n", myleader, myID);
        }
    }
#endif

#ifdef _SHOW_INFORMANT_GRAPH_
    fprintf(output, "digraph k_NN_informant {\n");
    fprintf(output, "\trankdir = LR;\n");
    fprintf(output, "\tnode [shape = circle];\n");
#   ifdef _SHOW_EDGE_LABEL_
    for (int i = 0; i < n; i++) {
        int myID = i + 1;
        for (int j = 0; j < KNN[i].k; j++) {
            int pID = KNN[i].list[j];
            int p = pID - 1;
            if ((KNN[i].radius > KNN[p].radius) ||
                (KNN[i].radius == KNN[p].radius && KNN[i].m < KNN[p].m) ||
                (KNN[i].radius == KNN[p].radius && KNN[i].m == KNN[p].m && KNN[i].score < KNN[p].score)) {
                KNN[i].sent++; KNN[p].received++;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        if (KNN[i].received == 0) {
            KNN[i].info = KNN[i].myvote / KNN[i].sent;
        }
    }
    for (int i = 0; i < n; i++) {
        int myID = i + 1;
        for (int j = 0; j < KNN[i].k; j++) {
            int pID = KNN[i].list[j];
            int p = pID - 1;
            if ((KNN[i].radius > KNN[p].radius) ||
                (KNN[i].radius == KNN[p].radius && KNN[i].m < KNN[p].m) ||
                (KNN[i].radius == KNN[p].radius && KNN[i].m == KNN[p].m && KNN[i].score < KNN[p].score)) {
                KNN[p].info += KNN[i].info / KNN[p].received;
            }
        }
    }
#   endif
    for (int i = 0; i < n; i++) {
        int myID = i + 1;
        for (int j = 0; j < KNN[i].k; j++) {
            int pID = KNN[i].list[j];
            int p = pID - 1;
            if ((KNN[i].radius > KNN[p].radius) ||
                (KNN[i].radius == KNN[p].radius && KNN[i].m < KNN[p].m) ||
                (KNN[i].radius == KNN[p].radius && KNN[i].m == KNN[p].m && KNN[i].score < KNN[p].score)) {
#   ifdef _SHOW_EDGE_LABEL_
                fprintf(output, "\tedge [label = \"%6.2f,%6.2f\"];\n", KNN[i].info, KNN[p].info);
#   endif
                fprintf(output, "\t%i -> %i;\n", myID, pID);
            }
        }
    }
#elif defined(_SHOW_INFORMANT_MAP_)
    knn_informant_map_header(n, K, output);
    for (int i = 0; i < n; i++) {
        int myID = i + 1;
        for (int j = 0; j < KNN[i].k; j++) {
            int pID = KNN[i].list[j];
            int p = pID - 1;
            if ((KNN[i].radius > KNN[p].radius) ||
                (KNN[i].radius == KNN[p].radius && KNN[i].m < KNN[p].m) ||
                (KNN[i].radius == KNN[p].radius && KNN[i].m == KNN[p].m && KNN[i].score < KNN[p].score)) {
                knn_informant_connect(myID, pID, output);
            }
        }
    }
#endif

    fprintf(output, "}\n");

    fclose(output);
}
