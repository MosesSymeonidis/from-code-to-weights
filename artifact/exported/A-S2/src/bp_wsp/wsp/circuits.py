"""Compile literal affine maps and hard-attention projection matrices."""
import hashlib
import numpy as np


class Circuits:
    def __init__(self,dtype=np.float64):
        self.dtype=dtype
        self.weights={}

    def linear(self,name,inputs,rows):
        matrix=np.zeros((inputs+1,len(rows)),dtype=self.dtype)
        for j,row in enumerate(rows):
            for i,coefficient in row.items():
                matrix[i,j]=coefficient
        matrix.flags.writeable=False
        self.weights[name]=matrix
        return matrix

    def digest(self):
        return hashlib.sha256(b''.join(w.astype('<f8').tobytes() for w in self.weights.values())).hexdigest()

    @property
    def count(self):
        return sum(w.size for w in self.weights.values())


def affine(x,w):
    return x@w[:-1]+w[-1]


class Attention:
    def __init__(self,c,name,query,key,value):
        self.query=c.linear(name+'.q',query[0],query[1])
        self.key=c.linear(name+'.k',key[0],key[1])
        self.value=c.linear(name+'.v',value[0],value[1])

    def __call__(self,query,source):
        scores=affine(query,self.query)@affine(source,self.key).T
        return affine(source,self.value)[scores.argmax(axis=1)]
