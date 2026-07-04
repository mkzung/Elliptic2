import pandas as pd
import torch
import random
import time
import pickle
import argparse
import os

#Parameters
parser = argparse.ArgumentParser(description="Preprocess the Elliptic2 dataset for GLASS and GNNSeg.")
parser.add_argument("--datapath", default=os.environ.get("ELLIPTIC2_DATAPATH", "./dataset"),
                    help="Folder with the unzipped Elliptic2 CSV files (default: ./dataset).")
DATAPATH = parser.parse_args().datapath

#Read in nodes
start = time.time()
feat = pd.read_csv(os.path.join(DATAPATH, "background_nodes.csv"))
print(list(feat.columns[1:]))
print(feat.head())
print("load background node time", time.time()-start)
print("total number of node: ",len(feat))
start = time.time()

#Read in Node ID
n2id = {}
maxid = 0
for row in feat.itertuples(index=True):
    n2id[row[1]] =int(row[0])
    maxid = max(int(row[0]),maxid)

print("store all nodes", time.time()-start)
start = time.time()
with open('n2id.pkl', 'wb') as fp:
    pickle.dump(n2id, fp)

#Read in edge list
edge = pd.read_csv(os.path.join(DATAPATH, "background_edges.csv"),usecols=["clId1","clId2"])
print("load background edge time", time.time()-start)
print("total number of edge: ",len(edge))
start = time.time()

file = open("./edge_list.txt","w")
for t in edge.itertuples(index=False):
    (c1,c2) = t
    if n2id[c1] > maxid:
        print("WARNING NODE OUT OF RANGE:",c1,n2id[c1])
    if n2id[c2] > maxid:
        print("WARNING NODE OUT OF RANGE:",c2,n2id[c2])
    file.write(str(n2id[c1])+" "+str(n2id[c2])+"\n")
file.close()
print("time to store edgelist", time.time()-start)


#Read in Subgraph

start = time.time()
cc = pd.read_csv(os.path.join(DATAPATH, "connected_components.csv"))
edge = pd.read_csv(os.path.join(DATAPATH, "edges.csv"))
node = pd.read_csv(os.path.join(DATAPATH, "nodes.csv"))
print("load rest time", time.time()-start)
start = time.time()

#Read in Subgraph ID
cc2id = {}
c=0
for row in cc.itertuples(index=True):
    cc2id[row[1]] =int(row[0])
    c+=1
print("number of subgraph ",c)

sub = {}
for row in node.itertuples(index=False):
    if cc2id[row[1]] in sub.keys():
        sub[cc2id[row[1]]] += "-"+str(n2id[row[0]])
    else:
        sub[cc2id[row[1]]] = str(n2id[row[0]])

#Generate Subgraph.pth
file = open("./subgraphs.pth","w")
counter = 0
for i in sub.keys():
    counter += 1
    label = cc.loc[i,"ccLabel"]
    if counter%10 <=7:
        file.write(sub[i]+"\t"+label+"\t"+"train\n")
    elif counter%10 ==8:
        file.write(sub[i]+"\t"+label+"\t"+"val\n")
    else:
        file.write(sub[i]+"\t"+label+"\t"+"test\n")
file.close()
print("generate subgraph.pth time: ", time.time()-start)

