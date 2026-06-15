clc;
clear all
close all
tic



format long;
format compact;

% Choose the problems to be tested. 

problemSet = [1:13];
for problemIndex = 1: 13

    problem = problemSet(problemIndex)

    % Define the dimension of the problem
    n = 2;

    switch problem        
        case 1
            lu = [-100 * ones(1, n); 100 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
         
        case 2
            lu = [-10 * ones(1, n); 10 * ones(1, n)];
            A = []; a = []; alpha = []; b = [];o=[]; M=[];
        
        case 3
            lu = [-100 * ones(1, n); 100 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
         
        case 4
            lu = [-100 * ones(1, n); 100 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
        
        case 5
            lu = [-30 * ones(1, n); 30 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
        
        case 6
            lu = [-100 * ones(1, n); 100 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
         
        case 7
            lu = [-1.28 * ones(1, n); 1.25 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
         
        case 8
            lu = [-500 * ones(1, n); 500 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
            
        case 9
            lu = [-5.12 * ones(1, n); 5.12 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
        
        case 10
            lu = [-32* ones(1, n); 32 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
        
        case 11
            lu = [-600* ones(1, n); 600 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
         
        case 12
            lu = [-50* ones(1, n); 50 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
            
        case 13
            lu = [-50* ones(1, n); 50 * ones(1, n)];
            A = []; a = []; alpha = []; b = []; o=[]; M=[];
       
    end

    % Main body which was provided by the authors
    
   % Main body which was provided by the authors

   
    ps = 30;
    maxFES = 300000;
     me = maxFES/ps;

    outcome = [];
    
    % The total number of runs
    totalTime = 1;

    for time = 1 : totalTime

        rand('state', sum(100 * clock));

     
        VRmin = repmat(lu(1, :), ps, 1);   
        VRmax = repmat(lu(2, :), ps, 1);       

        pop = VRmin + (VRmax - VRmin) .* rand(ps, n);   %generate the pop
        fit= benchmark_func(pop, problem, o, A, M, a, alpha, b);  %calculate the fitness of each benchmark problem
    end
    
    min(fit)
    
    
    
end