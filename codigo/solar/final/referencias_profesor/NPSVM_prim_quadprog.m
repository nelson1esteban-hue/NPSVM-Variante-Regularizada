function [Predict_Y,Sol] = NPSVM_prim_quadprog(TestX,DataTrain,P)
%==========================================================================
% NPSVM_PRIM_QUADPROG
%
% Nonparallel Support Vector Machine (NPSVM)
% Primal formulation solved with QUADPROG.
%
% -------------------------------------------------------------------------
% MODEL 1
%
%   min  0.5*||w1||^2
%        + C1*sum(Eta1 + Eta2)
%        + C3*sum(Xi2)
%
%   s.t.
%
%        A*w1 + b1*e1 <= epsilon*e1 + Eta1
%       -A*w1 - b1*e1 <= epsilon*e1 + Eta2
%       -B*w1 - b1*e2 >= e2 - Xi2
%
%        Eta1,Eta2,Xi2 >= 0
%
% -------------------------------------------------------------------------
% MODEL 2
%
%   min  0.5*||w2||^2
%        + C2*sum(Eta1b + Eta2b)
%        + C4*sum(Xi1)
%
%   s.t.
%
%        B*w2 + b2*e2 <= epsilon*e2 + Eta1b
%       -B*w2 - b2*e2 <= epsilon*e2 + Eta2b
%        A*w2 + b2*e1 >= e1 - Xi1
%
%        Eta1b,Eta2b,Xi1 >= 0
%
% -------------------------------------------------------------------------
% INPUT:
%
%   TestX         : m_test x n test data
%
%   DataTrain.A   : positive class samples
%   DataTrain.B   : negative class samples
%
%   P.c1
%   P.c2
%   P.c3
%   P.c4
%   P.epsilon
%
% -------------------------------------------------------------------------
% OUTPUT:
%
%   Predict_Y     : predicted labels in {-1,+1}
%
%   Sol.w1, Sol.b1
%   Sol.w2, Sol.b2
%
%   Sol.ScoreTest : continuous NPSVM classification score
%                   ScoreTest > 0 -> class +1
%                   ScoreTest < 0 -> class -1
%
%                   It can be used for ROC/AUC:
%
%                   [~,~,~,AUC] = ...
%                       perfcurve(Ytest,Sol.ScoreTest,1);
%
%   Sol.obj1, Sol.obj2
%   Sol.exitflag1, Sol.exitflag2
%   Sol.output1, Sol.output2
%   Sol.Total_Tcpu
%   Sol.Total_Twall
%
%==========================================================================

%% ======================= Initialization =============================

t_cpu_start  = cputime;
t_wall_start = tic;

A = DataTrain.A;
B = DataTrain.B;

[m1,n] = size(A);
m2     = size(B,1);

e1 = ones(m1,1);
e2 = ones(m2,1);

C1 = P.c1;
C2 = P.c2;
C3 = P.c3;
C4 = P.c4;

epsilon = P.epsilon;

%% ==================== QUADPROG options ==============================

options = optimoptions('quadprog',...
    'Algorithm','interior-point-convex',...
    'Display','off');

%% ===================================================================
% MODEL 1
%
% z1 = [w1; b1; Eta1; Eta2; Xi2]
% ====================================================================

t1_cpu0 = cputime;
t1_tic  = tic;

%% ---------------- Number of variables ------------------------------

N1 = n + 1 + 2*m1 + m2;

%% ---------------- Indices ------------------------------------------

idx_w1   = 1:n;

idx_b1   = n + 1;

idx_Eta1 = n + 2 : n + 1 + m1;

idx_Eta2 = n + 2 + m1 : n + 1 + 2*m1;

idx_Xi2  = n + 2 + 2*m1 : N1;

%% ---------------- Quadratic matrix ---------------------------------

H1 = sparse(N1,N1);

H1(idx_w1,idx_w1) = speye(n);

%% ---------------- Linear objective ---------------------------------

f1obj = zeros(N1,1);

f1obj(idx_Eta1) = C1;
f1obj(idx_Eta2) = C1;
f1obj(idx_Xi2)  = C3;

%% ---------------- Inequality constraints ---------------------------
%
% 1) A*w1 + b1*e1 - Eta1 <= epsilon*e1
%
% 2) -A*w1 - b1*e1 - Eta2 <= epsilon*e1
%
% 3) B*w1 + b1*e2 - Xi2 <= -e2
%

Aineq1 = [ ...
     sparse(A),  sparse(e1), -speye(m1), sparse(m1,m1), sparse(m1,m2);
    -sparse(A), -sparse(e1), sparse(m1,m1), -speye(m1), sparse(m1,m2);
     sparse(B),  sparse(e2), sparse(m2,m1), sparse(m2,m1), -speye(m2)
    ];

bineq1 = [ ...
    epsilon*e1;
    epsilon*e1;
    -e2
    ];

%% ---------------- Lower bounds -------------------------------------

lb1 = -inf(N1,1);

lb1(idx_Eta1) = 0;
lb1(idx_Eta2) = 0;
lb1(idx_Xi2)  = 0;

%% ---------------- Solve Model 1 ------------------------------------

[z1,obj1,exitflag1,output1] = quadprog( ...
    H1,f1obj,...
    Aineq1,bineq1,...
    [],[],...
    lb1,[],...
    [],options);

t1_wall = toc(t1_tic);
t1_cpu  = cputime - t1_cpu0;

%% ===================================================================
% MODEL 2
%
% z2 = [w2; b2; Eta1b; Eta2b; Xi1]
% ====================================================================

t2_cpu0 = cputime;
t2_tic  = tic;

%% ---------------- Number of variables ------------------------------

N2 = n + 1 + 2*m2 + m1;

%% ---------------- Indices ------------------------------------------

idx_w2    = 1:n;

idx_b2    = n + 1;

idx_Eta1b = n + 2 : n + 1 + m2;

idx_Eta2b = n + 2 + m2 : n + 1 + 2*m2;

idx_Xi1   = n + 2 + 2*m2 : N2;

%% ---------------- Quadratic matrix ---------------------------------

H2 = sparse(N2,N2);

H2(idx_w2,idx_w2) = speye(n);

%% ---------------- Linear objective ---------------------------------

f2obj = zeros(N2,1);

f2obj(idx_Eta1b) = C2;
f2obj(idx_Eta2b) = C2;
f2obj(idx_Xi1)   = C4;

%% ---------------- Inequality constraints ---------------------------
%
% 1) B*w2 + b2*e2 - Eta1b <= epsilon*e2
%
% 2) -B*w2 - b2*e2 - Eta2b <= epsilon*e2
%
% 3) -A*w2 - b2*e1 - Xi1 <= -e1
%

Aineq2 = [ ...
     sparse(B),  sparse(e2), -speye(m2), sparse(m2,m2), sparse(m2,m1);
    -sparse(B), -sparse(e2), sparse(m2,m2), -speye(m2), sparse(m2,m1);
    -sparse(A), -sparse(e1), sparse(m1,m2), sparse(m1,m2), -speye(m1)
    ];

bineq2 = [ ...
    epsilon*e2;
    epsilon*e2;
    -e1
    ];

%% ---------------- Lower bounds -------------------------------------

lb2 = -inf(N2,1);

lb2(idx_Eta1b) = 0;
lb2(idx_Eta2b) = 0;
lb2(idx_Xi1)   = 0;

%% ---------------- Solve Model 2 ------------------------------------

[z2,obj2,exitflag2,output2] = quadprog(H2,f2obj,...
    Aineq2,bineq2,...
    [],[],...
    lb2,[],...
    [],options);

t2_wall = toc(t2_tic);
t2_cpu  = cputime - t2_cpu0;

%% ===================================================================
% Check optimization status
% ====================================================================

if exitflag1 <= 0 || exitflag2 <= 0

    Predict_Y = NaN(size(TestX,1),1);

    Sol.w1 = [];
    Sol.b1 = [];

    Sol.w2 = [];
    Sol.b2 = [];

    Sol.ScoreTest = NaN(size(TestX,1),1);

    Sol.obj1 = obj1;
    Sol.obj2 = obj2;

    Sol.exitflag1 = exitflag1;
    Sol.exitflag2 = exitflag2;

    Sol.output1 = output1;
    Sol.output2 = output2;

    Sol.T_cpu1  = t1_cpu;
    Sol.T_cpu2  = t2_cpu;

    Sol.T_wall1 = t1_wall;
    Sol.T_wall2 = t2_wall;

    Sol.Total_Tcpu  = cputime - t_cpu_start;
    Sol.Total_Twall = toc(t_wall_start);

    return;
end

%% ===================================================================
% Extract solutions
% ====================================================================

w1 = z1(idx_w1);
b1 = z1(idx_b1);

Eta1 = z1(idx_Eta1);
Eta2 = z1(idx_Eta2);
Xi2  = z1(idx_Xi2);


w2 = z2(idx_w2);
b2 = z2(idx_b2);

Eta1b = z2(idx_Eta1b);
Eta2b = z2(idx_Eta2b);
Xi1   = z2(idx_Xi1);

%% ===================================================================
% Prediction
% ====================================================================

% Decision functions
Fun1Test = TestX*w1 + b1;
Fun2Test = TestX*w2 + b2;

%% ---------------- Geometric distances ------------------------------

norm1 = norm(w1) + eps;
norm2 = norm(w2) + eps;

dist1 = abs(Fun1Test)/norm1;
dist2 = abs(Fun2Test)/norm2;

%% ---------------- Continuous classification score ------------------
%
% ScoreTest > 0  -> closer to hyperplane 1 -> class +1
% ScoreTest < 0  -> closer to hyperplane 2 -> class -1
%
% This score can be used directly for ROC/AUC.

ScoreTest = dist2 - dist1;

%% ---------------- Predicted labels ---------------------------------

Predict_Y = ones(size(ScoreTest));

Predict_Y(ScoreTest < 0) = -1;

%% ===================================================================
% Output structure
% ====================================================================

%% ---------------- Hyperplanes --------------------------------------

Sol.w1 = w1;
Sol.b1 = b1;

Sol.w2 = w2;
Sol.b2 = b2;

%% ---------------- Decision functions -------------------------------

Sol.f1Test = Fun1Test;
Sol.f2Test = Fun2Test;

%% ---------------- Distances ----------------------------------------

Sol.dist1Test = dist1;
Sol.dist2Test = dist2;

%% ---------------- Continuous score ---------------------------------

Sol.ScoreTest = ScoreTest;

%% ---------------- Slack variables ----------------------------------

Sol.Eta11 = Eta1;
Sol.Eta12 = Eta2;
Sol.Xi2   = Xi2;

Sol.Eta21 = Eta1b;
Sol.Eta22 = Eta2b;
Sol.Xi1   = Xi1;

%% ---------------- Objective values ---------------------------------

Sol.obj1 = obj1;
Sol.obj2 = obj2;

%% ---------------- QUADPROG information -----------------------------

Sol.exitflag1 = exitflag1;
Sol.exitflag2 = exitflag2;

Sol.output1 = output1;
Sol.output2 = output2;

%% ---------------- Computational time -------------------------------

Sol.T_cpu1 = t1_cpu;
Sol.T_cpu2 = t2_cpu;

Sol.T_wall1 = t1_wall;
Sol.T_wall2 = t2_wall;

Sol.Total_Tcpu  = cputime - t_cpu_start;
Sol.Total_Twall = toc(t_wall_start);

end