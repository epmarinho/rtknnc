Leadership forest: implementation reference

The unchanged io-stuff.c module from Eraldo P. Marinho's KNN-graph
implementation contains the election and recursive enumeration routines.

Code coordinates in io-stuff.c:
  162-177: list_leadership_cluster recursively enumerates incoming electors.
  185-223: incoming votes accumulate in received[]. _SIMPLE_VOTE_ is active.
  224-246: each point elects its highest-scoring neighbour and is recorded in
           that neighbour's voter[] list. Strict > retains the first neighbour
           in a score tie; the neighbour-list order therefore matters.
  291-327: _SHOW_LEADERSHIP_MAP_ selects a head for each reciprocal pair and
           starts recursive enumeration. It compares score, then radius,
           then vertex index: greater score, smaller radius, smaller index.

Makefile line 13 selects _SHOW_LEADERSHIP_MAP_; lines 14-15 contain the
alternative GRAPH and TREE modes as commented options. Those output modes
do not all have identical complete-tie handling. The cited enumeration is
the MAP branch, not a claim about every output option.

The recursive routine skips a return to the selected head. Root selection
organises enumeration; it does not rewrite the stored myleader fields.
A rooted-forest drawing omits the root's reciprocal outgoing arrow.

These source references describe a one-favourite relation. The RTKNNC
backend in src/rtknnc/_clib separately traverses all visible neighbour links;
its benchmark execution is not changed by these reference files.

The source bytes and notices are preserved. This directory is an implementation
reference, not a complete standalone build: the companion KNN-graph headers
and other compilation units are not included here.
