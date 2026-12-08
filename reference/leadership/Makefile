#!/bin/make -f
INCLFLAGS=-I../include
CFLAGS=$(INCLFLAGS) $(OPTFLAGS) $(MCMODEL) $(DIRECTIVES)
LDFLAGS=-lm
objlist=io-stuff.o octree.o k-nn.o
mainexec=knn$(DIRECTIVES)
MCMODEL=-mcmodel=large

# Choose only one directive:
# DIRECTIVES=-D_WRITE_LABELED_DATASET_
# DIRECTIVES=-D_SHOW_INFORMANT_MAP_
# DIRECTIVES=-D_SHOW_INFORMANT_GRAPH_
DIRECTIVES=-D_SHOW_LEADERSHIP_MAP_
# DIRECTIVES=-D_SHOW_LEADERSHIP_GRAPH_
# DIRECTIVES=-D_SHOW_LEADERSHIP_TREE_
# DIRECTIVES=-D_K_NN_MAP_

default: dbg
$(mainexec): $(objlist) main.o
	+$(CC) -o ../bin/$@ $^ $(LDFLAGS)
indent:
	/usr/bin/indent -orig -ts2 -nuts -fca *.c
clean:
	$(RM) *.o
mostlyclean: clean
	$(RM) *~
dbg:
	+make $(mainexec) 'OPTFLAGS=-g'
gdb: dbg
fast:
	+make $(mainexec) 'OPTFLAGS=-Ofast'
