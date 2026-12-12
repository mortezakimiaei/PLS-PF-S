function driverME(mode)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Frozen validation comparison and prescribed-parameter examples.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if nargin<1||isempty(mode), mode='frozen'; end
repoRoot=fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(repoRoot,'solvers'),'-begin');
addpath(fullfile(repoRoot,'TE'),'-begin');
addpath(fullfile(repoRoot,'examples'),'-begin');
if strcmpi(mode,'prescribed')
    prescribed_examples(repoRoot);
    return
end
assert(strcmpi(mode,'frozen'),'Use driverME(''frozen'') or driverME(''prescribed'').');
close all
TEfile=fullfile(repoRoot,'TE','TE_validation_2027.mat');
resultDir=fullfile(repoRoot,'results');
figDir=fullfile(resultDir,'figures');
if ~exist(figDir,'dir'), mkdir(figDir); end
if ~exist(TEfile,'file')
    genTE('standard',TEfile,'global',3,2027);
end
S=load(TEfile,'TE'); TE=S.TE;
assert(isfield(TE,'seed')&&TE.seed==2027&&strcmpi(TE.mode,'standard')&&...
    strcmpi(TE.ganModel,'global')&&numel(TE.nameAbbr)==100,...
    'Use the seed-2027 globally monotone validation collection.');
families={'marl','robust_adversarial','gan'};
counts=zeros(1,3); dims=zeros(1,100);
for k=1:100
    P=TE.problem.(TE.nameAbbr{k});
    counts=counts+strcmp(P.family,families); dims(k)=P.dim;
end
if ~isequal(counts,[39,29,32])||min(dims)~=8||max(dims)~=117
    warning('Generated validation collection differs from the reported family counts or dimension range.');
end
clear S TE P
methods={'PLS-S-A1','PLS-R','EG','OGDA'};
opts=struct('nfmax',10000,'secmax',Inf,'tol',sqrt(2e-5),...
    'betaMax',1e3,'measureMemory',false,'recordHistory',false,'methods',{methods});
[results,~]=runExperiments(TEfile,fullfile(resultDir,'validation.csv'),'frozen',opts);
profileNF=plot_profile(results,methods,'nf','Residual evaluation ratio',...
    fullfile(figDir,'validation_nf_profile'));
profileTime=plot_profile(results,methods,'wallSeconds','Elapsed time ratio',...
    fullfile(figDir,'validation_time_profile'));
save(fullfile(figDir,'validation_profiles.mat'),'profileNF','profileTime','methods');
reported=[44944,51001,70333,100852];
fprintf('\n%-12s %10s %15s %15s\n','Method','Solved','Evaluations','Reported nf');
for j=1:numel(methods)
    R=results(results.method==string(methods{j}),:);
    solved=sum(R.success); total=sum(R.nf);
    fprintf('%-12s %4d/%-5d %15g %15d\n',methods{j},solved,height(R),total,reported(j));
    if solved~=100||total~=reported(j)
        warning('%s: generated results differ from the reported validation totals.',methods{j});
    end
end
fprintf('\nNumerical results: %s\nFigures: %s\n',resultDir,figDir);
end

function profile=plot_profile(R,methods,metric,xlabelText,filename)
% Performance profiles over all problems; unsuccessful runs have infinite ratios.
problems=unique(R.problem,'stable');
n=numel(problems); m=numel(methods);
C=inf(n,m);
for i=1:n
    for j=1:m
        ix=R.problem==problems(i)&R.method==string(methods{j});
        assert(nnz(ix)==1,'Expected one run per problem and method.');
        values=R.(metric); value=values(ix);
        if R.success(ix)&&isfinite(value)&&value>0
            C(i,j)=value;
        end
    end
end
best=min(C,[],2); ratios=inf(n,m);
ok=isfinite(best);
ratios(ok,:)=C(ok,:)./best(ok);
finiteRatios=ratios(isfinite(ratios));
xmax=max([2;finiteRatios(:)]);
tau=unique([1;finiteRatios(:);xmax]);
fraction=zeros(numel(tau),m);
for j=1:m
    for k=1:numel(tau)
        fraction(k,j)=sum(ratios(:,j)<=tau(k))/n;
    end
end
styles={'-','-.',':','--'};
fig=figure('Color','w'); hold on
for j=1:m
    stairs(tau,fraction(:,j),'LineWidth',1.8,'LineStyle',styles{j},...
        'DisplayName',methods{j});
end
hold off
set(gca,'XScale','log','FontSize',11,'FontWeight','bold');
xlim([1,xmax]); ylim([0,1.05]); grid on; box on
xlabel(xlabelText); ylabel('Fraction of problems');
legend('Location','southeast','Interpreter','none');
exportgraphics(fig,[filename,'.png'],'Resolution',300);
print(fig,[filename,'.eps'],'-depsc','-painters');
profile=struct('problems',problems,'costs',C,'ratios',ratios,...
    'tau',tau,'fraction',fraction);
end

function prescribed_examples(repoRoot)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Representative MARL, RAL and GAN-inspired experiments.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
close all
addpath(fullfile(repoRoot,'solvers'),'-begin');
addpath(fullfile(repoRoot,'TE'),'-begin');
TEfile = fullfile(repoRoot,'TE','TE.mat');
figDir = fullfile(repoRoot,'results','figures');
if ~exist(TEfile,'file')
    genTE('standard',TEfile,'global');
end
if ~exist(figDir,'dir'), mkdir(figDir); end
S = load(TEfile,'TE');
TE = S.TE;
assert(isfield(TE,'seed') && TE.seed==42 && ...
    isfield(TE,'ganModel') && strcmpi(TE.ganModel,'global'), ...
    'Use the seed-42 globally monotone test collection.');
problemNames = TE.nameAbbr([2,71,8]);
problemTitles = {'MARL','Robust adversarial learning','GAN'};
families = {'marl','robust_adversarial','gan'};
solverNames = {'PLS-S-Z2','OGDA','EG'};
lineStyles = {'-','--','-.'};
markers = {'^','o','s'};
accf = 1e-5;
nfmax = 10000;
secmax = Inf;
st = struct('prt',-1,'accf',sqrt(2*accf),'nfmax',nfmax,'secmax',secmax);
RESULT = struct();
P = []; points = []; neval = 0;

for ip = 1:numel(problemNames)
    pname = problemNames{ip};
    P = TE.problem.(pname);
    assert(strcmp(P.family,families{ip}), 'Unexpected representative problem.');
    phiStar = P.funf(P.xstar);
    for is = 1:numel(solverNames)
        solver = solverNames{is};
        tune = struct('L',P.L,'mu',0.48/P.L,'s',0.48/P.L,...
            'Deltaangle',0.9,'eta',1e-2,'ro',0.5,'zeta',1e-3,...
            'betaMax',1e3,'recordHistory',true);
        points = zeros(P.dim,nfmax);
        neval = 0;
        if strcmp(solver,'PLS-S-Z2')
            tune.state = '3HS';
            [xfinal,ffinal,info] = DFSdir(@evalOperator,P.x,st,tune);
        else
            tune.method = solver;
            [xfinal,ffinal,info] = MonotoneSolvers(@evalOperator,P.x,st,tune);
        end
        assert(neval==info.nf && numel(info.res)==info.nf,...
            'Residual history is incomplete: %s',info.error);
        objerr = zeros(neval,1);
        dist = zeros(neval,1);
        for k = 1:neval
            objerr(k) = abs(P.funf(points(:,k))-phiStar);
            dist(k) = norm(points(:,k)-P.xstar(:));
        end
        fieldSolver = matlab.lang.makeValidName(solver);
        RESULT.(pname).(fieldSolver) = struct('nf',info.evalNf,...
            'f',0.5*info.res.^2,'res',info.res,'objerr',objerr,...
            'dist',dist,'x',xfinal,'ffinal',ffinal,'info',info);
        fprintf('%s %-12s nf=%d residual=%.6e %s\n',...
            pname,solver,info.nf,info.qso,info.error);
    end
    plotHistory('f','log10(0.5 ||E(x)||^2)','_log_merit_nf',true);
    plotHistory('objerr','log10 |Phi(x)-Phi(x*)|','_log_objective_error_nf',false);
end
resultFile = fullfile(figDir,'three_learning_examples_results.mat');
save(resultFile,'RESULT','problemNames','problemTitles','solverNames',...
    'accf','nfmax','secmax');
fprintf('Results saved in:\n%s\n',resultFile);

    function E = evalOperator(xcur)
        E = P.funE(xcur);
        neval = neval+1;
        points(:,neval) = xcur(:);
    end

    function plotHistory(field,ylabelText,suffix,showTolerance)
        fig = figure('Name',problemTitles{ip},'Color','w');
        hold on
        for j = 1:numel(solverNames)
            name = matlab.lang.makeValidName(solverNames{j});
            H = RESULT.(pname).(name);
            markerStep = max(1,floor(numel(H.nf)/12));
            plot(H.nf,log10(max(H.(field),realmin)),...
                'LineWidth',1.8,'LineStyle',lineStyles{j},...
                'Marker',markers{j},'MarkerIndices',1:markerStep:numel(H.nf),...
                'DisplayName',solverNames{j});
        end
        if showTolerance
            yline(log10(accf),'--','Tolerance','HandleVisibility','off');
        end
        hold off
        xlabel('Residual evaluations'); ylabel(ylabelText);
        grid on; box on;
        lgd = legend('Location','best','Interpreter','none');
        set(lgd,'FontWeight','bold');
        set(gca,'FontSize',11,'FontWeight','bold');
        figName = fullfile(figDir,[pname,suffix]);
        exportgraphics(fig,[figName,'.png'],'Resolution',300);
        print(fig,[figName,'.eps'],'-depsc','-painters');
    end
end
