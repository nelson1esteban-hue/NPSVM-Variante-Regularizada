%% Cross Validation for Modified NPSVM
clear; clc; close all;

addpath(genpath('Dataset_binario'));
addpath(genpath('NPSVM'));

%% ======================= Model =====================================
modelName = 'Linear';

%% ======================= Output folders =============================
mainFolder   = 'Results_NPSVM_mod';
outputFolder = fullfile(mainFolder,modelName);

if ~exist(mainFolder,'dir')
    mkdir(mainFolder);
end

if ~exist(outputFolder,'dir')
    mkdir(outputFolder);
end

%% ======================= Load dataset ===============================
%dataFile = 'ripley_dataset.mat';     load(dataFile); datasetName = 'Ripley';

% dataFile = 'sonar.mat';            load(dataFile); datasetName = 'Sonar';
%dataFile = 'heart_statlogN.mat';    load(dataFile); datasetName = 'Heart';
% dataFile = 'bupa_liverN.mat';       load(dataFile); datasetName = 'Bupa';
% dataFile = 'ionosphereN.mat';       load(dataFile); datasetName = 'Ionosphere';
% dataFile = 'breastcancer.mat';     load(dataFile); datasetName = 'BreastCancer';
% dataFile = 'australian.mat';       load(dataFile); datasetName = 'Australian';
% dataFile = 'diabetes.mat';         load(dataFile); datasetName = 'Diabetes';
% dataFile = 'german_credit.mat';    load(dataFile); datasetName = 'GermanCredit';
% dataFile = 'splice.mat';           load(dataFile); datasetName = 'Splice';
% dataFile = 'x18data.mat';          load(dataFile); datasetName = 'Solar';
% dataFile = 'x23data.mat';          load(dataFile); datasetName = 'Yeast4';
% dataFile = 'yeast3.mat';           load(dataFile); datasetName = 'Yeast3';
% dataFile = 'titanic.mat';          load(dataFile); datasetName = 'Titanic';
% dataFile = 'segment0_n.mat';       load(dataFile); datasetName = 'Segment0';
% dataFile = 'image.mat';            load(dataFile); datasetName = 'Image';
% dataFile = 'waveformBin.mat';      load(dataFile); datasetName = 'WaveformBin';
% dataFile = 'phoneme.mat';          load(dataFile); datasetName = 'Phoneme';
% dataFile = 'ring_n.mat';           load(dataFile); datasetName = 'Ring';
% dataFile = 'abalone19.mat';        load(dataFile); datasetName = 'Abalone19';

%

fprintf('Dataset cargado: %s (%s)\n',datasetName,dataFile);

[m,n] = size(X);

Y = Y(:);

%% ======================= CV setup ==================================
CV = 10;

Cl = -7;
Ch =  7;

epsilon_list = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5];
nEps = numel(epsilon_list);

C_values = 2.^(Cl:Ch);
nC = numel(C_values);

%% ==================================================================
% Result matrices
%
% Dimensions:
%
%   (epsilon, C1=C2, C3=C4)
%
% ===================================================================

meanBACCU = nan(nEps,nC,nC);
meanACCU  = nan(nEps,nC,nC);
meanAUC   = nan(nEps,nC,nC);
meanF1    = nan(nEps,nC,nC);
FailedFolds = nan(nEps,nC,nC);

stdBACCU = nan(nEps,nC,nC);
stdACCU  = nan(nEps,nC,nC);
stdAUC   = nan(nEps,nC,nC);
stdF1    = nan(nEps,nC,nC);

%% ======================= Model parameters ===========================
P = struct();

P.kerfPara.type = 'lin';

fprintf('\n=== Cross-validation for Modified NPSVM ===\n');
fprintf('Model   : %s\n',modelName);
fprintf('Dataset : %s\n',datasetName);
fprintf('Samples : %d\n',m);
fprintf('Features: %d\n',n);
fprintf('CV      : %d folds\n\n',CV);

totalStart = tic;

%% ==================================================================
% Main loops
% ===================================================================

for e = 1:nEps

    P.epsilon = epsilon_list(e);

    fprintf('\n>>> Evaluating epsilon = %.2f (%d/%d)\n',...
        P.epsilon,e,nEps);

    for i = 1:nC

        % Assumption:
        %
        % C1 = C2
        %
        P.c1 = C_values(i);
        P.c2 = C_values(i);

        for j = 1:nC

            % Assumption: C3 = C4
            %
            P.c3 = C_values(j);
            P.c4 = C_values(j);

            % Number of failed folds for this configuration
            failedCount = 0;
            %% ---------------- Fold metrics --------------------------

            BACCU = nan(CV,1);
            ACCU  = nan(CV,1);
            AUC   = nan(CV,1);
            F1    = nan(CV,1);

            %% =======================================================
            % Cross-validation folds
            % ========================================================

            for fold = 1:CV

                tst = perm(fold:CV:m);
                trn = setdiff(1:m,tst);

                Xa = X(trn,:);
                Ya = Y(trn);

                Xt = X(tst,:);
                Yt = Y(tst);

                %% ---------------- Training sets ---------------------

                DataTrain.A = Xa(Ya ==  1,:);
                DataTrain.B = Xa(Ya == -1,:);

                try

                    %% ===============================================
                    % Train Modified NPSVM
                    % ================================================

                    [Pred,Sol] = Mod_NPSVM_prim_qp(Xt,DataTrain,P);

                    %% ===============================================
                    % Check solver result
                    % ================================================

                    if Sol.exitflag1 <= 0 || Sol.exitflag2 <= 0
                        failedCount = failedCount + 1;
                        warning(['Solver failure: fold=%d | eps=%.2f | ' ...
                            'C1=2^{%d} | C3=2^{%d}'],...
                            fold,P.epsilon,...
                            Cl+i-1,Cl+j-1);
                        continue;
                    end

                    %% ===============================================
                    % BACCU, ACCU and F1
                    % ================================================

                    [BACCU(fold),ACCU(fold),F1(fold)] = ...
                        medi_auc_accu(Pred,Yt);

                    %% ===============================================
                    % AUC
                    %
                    % IMPORTANT:
                    %
                    % Use continuous Modified NPSVM score, not Pred.
                    %
                    % Positive class = +1
                    % ================================================

                    if numel(unique(Yt)) == 2

                        [~,~,~,AUC(fold)] = ...
                            perfcurve(Yt,Sol.ScoreTest,1);

                    else

                        AUC(fold) = NaN;

                    end

                catch ME
                     failedCount = failedCount + 1;
                    warning(['Fail: fold=%d | eps=%.2f | ' ...
                        'C1=2^{%d} | C3=2^{%d}\n%s'],...
                        fold,P.epsilon,...
                        Cl+i-1,Cl+j-1,...
                        ME.message);

                end

            end

            %% =======================================================
            % Mean metrics
            % ========================================================

            meanBACCU(e,i,j) = mean(BACCU,'omitnan');
            meanACCU(e,i,j)  = mean(ACCU,'omitnan');
            meanAUC(e,i,j)   = mean(AUC,'omitnan');
            meanF1(e,i,j)    = mean(F1,'omitnan');
            FailedFolds(e,i,j) = failedCount;

            %% =======================================================
            % Standard deviations
            % ========================================================

            stdBACCU(e,i,j) = std(BACCU,'omitnan');
            stdACCU(e,i,j)  = std(ACCU,'omitnan');
            stdAUC(e,i,j)   = std(AUC,'omitnan');
            stdF1(e,i,j)    = std(F1,'omitnan');

            %% =======================================================
            % Display
            % ========================================================

            fprintf([' eps=%.2f | C1=C2=2^{%2d} | ' ...
                     'C3=C4=2^{%2d} | ' ...
                     'BACCU=%.4f | AUC=%.4f | ACCU=%.4f\n'],...
                P.epsilon,...
                Cl+i-1,...
                Cl+j-1,...
                meanBACCU(e,i,j),...
                meanAUC(e,i,j),...
                meanACCU(e,i,j));

        end
    end
end

totalTime = toc(totalStart);

fprintf('\nTotal CV time = %.2f s\n',totalTime);

%% ==================================================================
% Select best configurations
% ===================================================================

[maxBACCU,idxB] = max(meanBACCU(:),[],'omitnan');
[maxAUC,idxU]   = max(meanAUC(:),[],'omitnan');
[maxACCU,idxA]  = max(meanACCU(:),[],'omitnan');

%% ---------------- Best BACCU ---------------------------------------

[idxEpsB,idxCB1,idxCB3] = ...
    ind2sub(size(meanBACCU),idxB);

%% ---------------- Best AUC -----------------------------------------

[idxEpsU,idxCU1,idxCU3] = ...
    ind2sub(size(meanAUC),idxU);

%% ---------------- Best ACCU ----------------------------------------

[idxEpsA,idxCA1,idxCA3] = ...
    ind2sub(size(meanACCU),idxA);

%% ==================================================================
% Print best configurations
% ===================================================================

fprintf('\n============================================================\n');
fprintf('                 BEST CONFIGURATIONS\n');
fprintf('============================================================\n');

fprintf(['Best BACCU = %.4f | eps=%.2f | ' ...
         'C1=C2=2^{%d} | C3=C4=2^{%d}\n'],...
    maxBACCU,...
    epsilon_list(idxEpsB),...
    Cl+idxCB1-1,...
    Cl+idxCB3-1);

fprintf(['Best AUC   = %.4f | eps=%.2f | ' ...
         'C1=C2=2^{%d} | C3=C4=2^{%d}\n'],...
    maxAUC,...
    epsilon_list(idxEpsU),...
    Cl+idxCU1-1,...
    Cl+idxCU3-1);

fprintf(['Best ACCU  = %.4f | eps=%.2f | ' ...
         'C1=C2=2^{%d} | C3=C4=2^{%d}\n'],...
    maxACCU,...
    epsilon_list(idxEpsA),...
    Cl+idxCA1-1,...
    Cl+idxCA3-1);

%% ==================================================================
% Metrics at each best configuration
% ===================================================================

% ---------------- Best BACCU configuration ---------------------------

bestBACCU_eps = epsilon_list(idxEpsB);
bestBACCU_C1  = C_values(idxCB1);
bestBACCU_C3  = C_values(idxCB3);

BACCU_at_bestBACCU = meanBACCU(idxEpsB,idxCB1,idxCB3);
AUC_at_bestBACCU   = meanAUC(idxEpsB,idxCB1,idxCB3);
ACCU_at_bestBACCU  = meanACCU(idxEpsB,idxCB1,idxCB3);
F1_at_bestBACCU    = meanF1(idxEpsB,idxCB1,idxCB3);

stdBACCU_at_bestBACCU = stdBACCU(idxEpsB,idxCB1,idxCB3);
stdAUC_at_bestBACCU   = stdAUC(idxEpsB,idxCB1,idxCB3);
stdACCU_at_bestBACCU  = stdACCU(idxEpsB,idxCB1,idxCB3);
stdF1_at_bestBACCU    = stdF1(idxEpsB,idxCB1,idxCB3);


% ---------------- Best AUC configuration -----------------------------

bestAUC_eps = epsilon_list(idxEpsU);
bestAUC_C1  = C_values(idxCU1);
bestAUC_C3  = C_values(idxCU3);

BACCU_at_bestAUC = meanBACCU(idxEpsU,idxCU1,idxCU3);
AUC_at_bestAUC   = meanAUC(idxEpsU,idxCU1,idxCU3);
ACCU_at_bestAUC  = meanACCU(idxEpsU,idxCU1,idxCU3);
F1_at_bestAUC    = meanF1(idxEpsU,idxCU1,idxCU3);

stdBACCU_at_bestAUC = stdBACCU(idxEpsU,idxCU1,idxCU3);
stdAUC_at_bestAUC   = stdAUC(idxEpsU,idxCU1,idxCU3);
stdACCU_at_bestAUC  = stdACCU(idxEpsU,idxCU1,idxCU3);
stdF1_at_bestAUC    = stdF1(idxEpsU,idxCU1,idxCU3);


% ---------------- Best ACCU configuration ----------------------------

bestACCU_eps = epsilon_list(idxEpsA);
bestACCU_C1  = C_values(idxCA1);
bestACCU_C3  = C_values(idxCA3);

BACCU_at_bestACCU = meanBACCU(idxEpsA,idxCA1,idxCA3);
AUC_at_bestACCU   = meanAUC(idxEpsA,idxCA1,idxCA3);
ACCU_at_bestACCU  = meanACCU(idxEpsA,idxCA1,idxCA3);
F1_at_bestACCU    = meanF1(idxEpsA,idxCA1,idxCA3);

stdBACCU_at_bestACCU = stdBACCU(idxEpsA,idxCA1,idxCA3);
stdAUC_at_bestACCU   = stdAUC(idxEpsA,idxCA1,idxCA3);
stdACCU_at_bestACCU  = stdACCU(idxEpsA,idxCA1,idxCA3);
stdF1_at_bestACCU    = stdF1(idxEpsA,idxCA1,idxCA3);

%% ==================================================================
% Surface grids
% ===================================================================

C_exponents = Cl:Ch;

[C1grid,C3grid] = meshgrid(C_exponents,C_exponents);

%% ======================= BACCU surface ==============================

epsBACCU = epsilon_list(idxEpsB);

Z_BACCU = squeeze(meanBACCU(idxEpsB,:,:))';

fig1 = figure;

surf(C1grid,C3grid,Z_BACCU);

xlabel('log_2(C_1) = log_2(C_2)');
ylabel('log_2(C_3) = log_2(C_4)');
zlabel('BACCU');

title(sprintf('%s - BACCU - \\epsilon = %.2f',...
    datasetName,epsBACCU));

grid on;
box on;
view(135,30);

baseFigName = sprintf( ...
    '%s_BACCU_eps_%0.2f',...
    datasetName,epsBACCU);

savefig(fig1,...
    fullfile(outputFolder,[baseFigName '.fig']));

exportgraphics(fig1,...
    fullfile(outputFolder,[baseFigName '.png']),...
    'Resolution',300);

print(fig1,...
    fullfile(outputFolder,[baseFigName '.eps']),...
    '-depsc');

%% ======================= AUC surface ================================

epsAUC = epsilon_list(idxEpsU);

Z_AUC = squeeze(meanAUC(idxEpsU,:,:))';

fig2 = figure;

surf(C1grid,C3grid,Z_AUC);

xlabel('log_2(C_1) = log_2(C_2)');
ylabel('log_2(C_3) = log_2(C_4)');
zlabel('AUC');

title(sprintf('%s - AUC - \\epsilon = %.2f',...
    datasetName,epsAUC));

grid on;
box on;
view(135,30);

baseFigName = sprintf( ...
    '%s_AUC_eps_%0.2f',...
    datasetName,epsAUC);

savefig(fig2,...
    fullfile(outputFolder,[baseFigName '.fig']));

exportgraphics(fig2,...
    fullfile(outputFolder,[baseFigName '.png']),...
    'Resolution',300);

print(fig2,...
    fullfile(outputFolder,[baseFigName '.eps']),...
    '-depsc');

%% ======================= ACCU surface ===============================

epsACCU = epsilon_list(idxEpsA);

Z_ACCU = squeeze(meanACCU(idxEpsA,:,:))';

fig3 = figure;

surf(C1grid,C3grid,Z_ACCU);

xlabel('log_2(C_1) = log_2(C_2)');
ylabel('log_2(C_3) = log_2(C_4)');
zlabel('ACCU');

title(sprintf('%s - ACCU - \\epsilon = %.2f',...
    datasetName,epsACCU));

grid on;
box on;
view(135,30);

baseFigName = sprintf( ...
    '%s_ACCU_eps_%0.2f',...
    datasetName,epsACCU);

savefig(fig3,...
    fullfile(outputFolder,[baseFigName '.fig']));

exportgraphics(fig3,...
    fullfile(outputFolder,[baseFigName '.png']),...
    'Resolution',300);

print(fig3,...
    fullfile(outputFolder,[baseFigName '.eps']),...
    '-depsc');

%% ======================= Timestamp =================================
timestamp = datestr(now,'yyyymmdd_HHMMSS');

%% ==================================================================
% Save best configurations in CSV
% ===================================================================

BestMetric = {
    'BACCU'
    'AUC'
    'ACCU'
    };

Epsilon = [
    bestBACCU_eps
    bestAUC_eps
    bestACCU_eps
    ];

C1_exp = [
    Cl + idxCB1 - 1
    Cl + idxCU1 - 1
    Cl + idxCA1 - 1
    ];

C3_exp = [
    Cl + idxCB3 - 1
    Cl + idxCU3 - 1
    Cl + idxCA3 - 1
    ];

C1_value = [
    bestBACCU_C1
    bestAUC_C1
    bestACCU_C1
    ];

C3_value = [
    bestBACCU_C3
    bestAUC_C3
    bestACCU_C3
    ];

BACCU_mean = [
    BACCU_at_bestBACCU
    BACCU_at_bestAUC
    BACCU_at_bestACCU
    ];

BACCU_std = [
    stdBACCU_at_bestBACCU
    stdBACCU_at_bestAUC
    stdBACCU_at_bestACCU
    ];

AUC_mean = [
    AUC_at_bestBACCU
    AUC_at_bestAUC
    AUC_at_bestACCU
    ];

AUC_std = [
    stdAUC_at_bestBACCU
    stdAUC_at_bestAUC
    stdAUC_at_bestACCU
    ];

ACCU_mean = [
    ACCU_at_bestBACCU
    ACCU_at_bestAUC
    ACCU_at_bestACCU
    ];

ACCU_std = [
    stdACCU_at_bestBACCU
    stdACCU_at_bestAUC
    stdACCU_at_bestACCU
    ];

F1_mean = [
    F1_at_bestBACCU
    F1_at_bestAUC
    F1_at_bestACCU
    ];

F1_std = [
    stdF1_at_bestBACCU
    stdF1_at_bestAUC
    stdF1_at_bestACCU
    ];

BestResults = table( ...
    BestMetric,...
    Epsilon,...
    C1_exp,...
    C3_exp,...
    C1_value,...
    C3_value,...
    BACCU_mean,...
    BACCU_std,...
    AUC_mean,...
    AUC_std,...
    ACCU_mean,...
    ACCU_std,...
    F1_mean,...
    F1_std);

csvFilename = sprintf( ...
    'Best_%s_%s_%s.csv',...
    modelName,datasetName,timestamp);

csvFullFilename = fullfile(outputFolder,csvFilename);

writetable(BestResults,csvFullFilename);

fprintf('\nBest configurations saved in:\n%s\n',csvFullFilename);

%% ==================================================================
% Save MAT results
% ===================================================================

filename = sprintf( ...
    'Results_%s_%s_%s.mat',...
    modelName,datasetName,timestamp);

fullFilename = fullfile(outputFolder,filename);

save(fullFilename,...
    'meanBACCU','meanACCU','meanAUC','meanF1',...
    'stdBACCU','stdACCU','stdAUC','stdF1',...
    'epsilon_list','C_values','Cl','Ch','CV',...
    'maxBACCU','maxAUC','maxACCU',...
    'idxEpsB','idxCB1','idxCB3',...
    'idxEpsU','idxCU1','idxCU3',...
    'idxEpsA','idxCA1','idxCA3',...
    'bestBACCU_eps','bestBACCU_C1','bestBACCU_C3',...
    'bestAUC_eps','bestAUC_C1','bestAUC_C3',...
    'bestACCU_eps','bestACCU_C1','bestACCU_C3',...
    'BACCU_at_bestBACCU','AUC_at_bestBACCU',...
    'ACCU_at_bestBACCU','F1_at_bestBACCU',...
    'BACCU_at_bestAUC','AUC_at_bestAUC',...
    'ACCU_at_bestAUC','F1_at_bestAUC',...
    'BACCU_at_bestACCU','AUC_at_bestACCU',...
    'ACCU_at_bestACCU','F1_at_bestACCU',...
    'stdBACCU_at_bestBACCU','stdAUC_at_bestBACCU',...
    'stdACCU_at_bestBACCU','stdF1_at_bestBACCU',...
    'stdBACCU_at_bestAUC','stdAUC_at_bestAUC',...
    'stdACCU_at_bestAUC','stdF1_at_bestAUC',...
    'stdBACCU_at_bestACCU','stdAUC_at_bestACCU',...
    'stdACCU_at_bestACCU','stdF1_at_bestACCU',...
    'P','perm',...
    'dataFile','datasetName','modelName',...
    'totalTime');

fprintf('\nResults saved in:\n%s\n',fullFilename);

fprintf('\nFigures saved in:\n%s\n',outputFolder);