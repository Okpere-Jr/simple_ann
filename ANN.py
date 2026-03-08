import random
from decimal import Decimal, ROUND_HALF_UP



class Node:
    def __init__(self,inNum=1):
        self.inNum = inNum
        self.inputs = [0]*inNum
        self.weight = [1/inNum]*inNum

    def receive(self,array = []):
        self.inputs = []
        for turing in array:
            self.inputs.append(turing.retrieve_value())

    def receive_weights(self,weight_list):
        self.weight = weight_list
        imperator = sum(self.weight)
        if imperator != 0:
            self.weight = [(vester/imperator) for vester in self.weight]

    def adjust_weight(self,index,sep):
        self.weight[index] += sep
        imperator = sum(self.weight)
        if imperator != 0:
            self.weight = [(vester/imperator) for vester in self.weight]

    def retrieve_value(self):
        retval = 0
        for i in range(self.inNum):
            retval+= (self.inputs[i]*self.weight[i])
        return retval


class InNode (Node):
    def get_input(self,num):
        self.value = num
        
    def retrieve_value(self):
        return self.value

        
class ANN:
    def __init__(self,path_list=[],**flags):
        self.layers=len(path_list)
        self.path_list=path_list
        self.node_library = {}
        self.flags = list(flags)
        for flag in list(flags):
            self.node_library[flag] = InNode()
            self.node_library[flag].get_input(flags[flag])
        for i in range(self.layers):
            for j in range(path_list[i]):
                if i: 
                    self.node_library[f"{i} {j}"] = Node(path_list[i-1]) 
                else:
                    self.node_library[f"0 {j}"] = Node(len(flags))
        self.run_through()
        
    def run_through(self):
        for i in range(len(self.path_list)):
            for j in range(self.path_list[i]):
                if i: 
                    self.node_library[f"{i} {j}"].receive([self.node_library[f"{i-1} {k}"] for k in range (len(self.path_list[i-1]))])
                else:
                    self.node_library[f"0 {j}"].receive([self.node_library[flag] for flag in self.flags])
                    
    def train(self,datafile,step = 0.5,margin=0.001):
        new_query = 0
        corpus = []
        target = []
        avg = [1,0,1]
        with open(datafile) as file:
            for line in file:
                if line == "\n" :
                    new_query = 0
                else :
                    new_query = (new_query+1)%3
                    if new_query == 1:
                        corpus.append([float( x) for x in line.split()])
                    else:
                        target.append([float( x) for x in line.split()])
        while abs(avg[1]-avg[0]) + abs(avg[2]-avg[1]) > 2* margin:
            avg = avg[1:]
            avg.append(self.internal_train(corpus,target,step))

    def internal_train(self,corpus,target,step):
        forest = []
        nod = self.node_library[random.choice(list(self.node_library))]
        for i in range(nod.inNum):
            nod.adjust_weight(i,0.1)
            forest.append(self.find_loss(corpus,target))
            nod.adjust_weight(i,-0.1)
        nod.adjust_weight(forest.index(min(forest)),-1*step)
        return min(forest)
            
    def find_loss(self,corpus,target):
        result = []
        for test in corpus:
            chip={}
            for i,flag in enumerate(self.flags):
                chip[flag]=test[i]
            self.predict(**chip)
            result.append(self.outputs())
        return sum([abs(target[i][j] - result[i][j]) for j in range(len(result[i])) for i in range(len(result))]) / len(result)
    
    def construct_node_library(self,biglist):
        for i,elem in enumerate(list(self.node_library)):
            self.node_library[elem] = biglist[i]

    def predict(self,**flags):
        for flag in flags:
            self.node_library[flag].get_input(flags[flag])
        self.run_through()

    def outputs(self):
        if self.path_list:
            return [(self.node_library[f"{self.layers-1} {j}"].retrieve_value()) for j in range(self.path_list[-1])]
        return [(self.node_library[k].retrieve_value()) for k in list(self.node_library)]
    
    def print_params(self):
        print("The parameters are given as:", [self.node_library[cell].weight for cell in self.node_library])
        
    def print_subvals(self):
        print("The values, by node are given by are given as:", [self.node_library[cell].retrieve_value() for cell in self.node_library])
