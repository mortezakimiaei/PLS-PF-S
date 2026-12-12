function [results,summary]=runExperiments(benchmarkFile,outfile,study,opts)
% Run paired experiments with a common residual-evaluation budget.
% Each function evaluation is monitored by ResidualMonitor; generation,
% initial metadata and output serialization are excluded from solver cost.
% Example: opts=struct('nfmax',10000,'secmax',Inf);
% runExperiments('TE.mat','ablation.csv','ablation',opts)
% Studies: frozen, comparison, ablation, scaling, tuning.
% opts.methods: optional cell array of names from the study (or full list).
% opts.problemIDs: numeric indices or cell array of exact stored names.
% opts.recordHistory: save histories (false by default for memory studies).
% opts.allowDomainOnly: true only for separately labeled legacy GAN tests.
if nargin<2||isempty(outfile), outfile='comparison.csv'; end
if nargin<3||isempty(study), study='comparison'; end
if nargin<4||isempty(opts), opts=struct(); end
if ~isfield(opts,'nfmax'), opts.nfmax=10000; end
if ~isfield(opts,'secmax'), opts.secmax=Inf; end
if ~isfield(opts,'tol'), opts.tol=sqrt(2e-5); end
if ~isfield(opts,'recordHistory'), opts.recordHistory=false; end
if ~isfield(opts,'allowDomainOnly'), opts.allowDomainOnly=false; end
if ~isfield(opts,'betaMax'), opts.betaMax=1e3; end
if ~isfield(opts,'measureMemory'), opts.measureMemory=true; end
if ~isfield(opts,'seed'), opts.seed=2026; end
assert(isscalar(opts.nfmax)&&isfinite(opts.nfmax)&&opts.nfmax>=1&&...
    opts.nfmax==floor(opts.nfmax),'Use a finite positive integer evaluation budget.');
S=load(benchmarkFile,'TE'); TE=S.TE; clear S
if isfield(TE,'nameAbbr'), names=TE.nameAbbr(:); else, names=fieldnames(TE.problem); end
if isfield(opts,'problemIDs')
    if isnumeric(opts.problemIDs), names=names(opts.problemIDs);
    else, names=cellstr(string(opts.problemIDs)); end
end
assert(~isempty(names),'No selected problems.');
% Validate all selected instances before starting; never mix domain-only
% problems into a claimed globally monotone benchmark without explicit opt-in.
for j=1:numel(names)
    P=TE.problem.(names{j}); [family,~,globalOK]=metadata(P,names{j});
    if ~globalOK&&~opts.allowDomainOnly
        error('Problem %s (%s) is domain-only. Use global benchmark or explicit allowDomainOnly.',names{j},family);
    end
end
base={'FR','PR','HS','DY','LS','DL','HZ','Z1','Z2','An1','An2','De','A1','A2','A3','A4','A5','A6','A7','A8'};
allNames=[strcat('PLS-S-',base),strcat('PF-S-',base),{'PLS-R','PF-R','EG','OGDA','EAG','FOGDA',...
    'PLS-S-Z2-no-angle','PLS-S-Z2-no-scale'}];
frozenNames={'PLS-S-A1','PLS-R','EG','OGDA'};
switch lower(study)
    case 'frozen', methods=frozenNames;
    case 'comparison', methods=allNames(1:end-2);
    case 'ablation', methods={'PLS-S-Z2','PLS-R','PLS-S-Z2-no-angle','PLS-S-Z2-no-scale','PF-S-Z2','PF-R'};
    case 'scaling', methods={'PLS-S-Z2','PF-S-Z2','PLS-R','PF-R','EG','OGDA','EAG','FOGDA'};
    case 'tuning', methods={'EG','OGDA','EAG','FOGDA'};
    otherwise, error('Unknown study.');
end
if isfield(opts,'methods'), methods=cellstr(string(opts.methods)); end
assert(~isempty(methods)&&all(ismember(methods,allNames)),'Unknown method selection.');
assert(numel(unique(methods))==numel(methods),'Duplicate method selection.');
if strcmpi(study,'frozen')
    assert(all(ismember(methods,frozenNames)),'Unknown frozen configuration.');
end
if strcmpi(study,'tuning')
    % Optional prespecified sensitivity grid. Use a SEPARATE training file
    % (not the final test instances) if using this to select parameters.
    assert(all(ismember(methods,{'EG','OGDA','EAG','FOGDA'})),'Tuning study is for classical methods.');
    if ~isfield(opts,'stepFactors'), opts.stepFactors=[0.05,0.10,0.20,0.35,0.48]; end
    assert(isvector(opts.stepFactors)&&~isempty(opts.stepFactors)&&...
        all(isfinite(opts.stepFactors))&&all(opts.stepFactors>0)&&...
        numel(unique(opts.stepFactors))==numel(opts.stepFactors),'Invalid tuning grid.');
    factors=opts.stepFactors(:)';
else
    factors=0.48;
end
st=struct('accf',opts.tol,'nfmax',opts.nfmax,'secmax',opts.secmax,'prt',-1);
nRuns=numel(names)*numel(methods)*numel(factors);
rows=cell(nRuns,1); histories={}; row=0;
if opts.recordHistory, histories=cell(nRuns,1); end
rng(opts.seed); % fixed method execution order randomization per instance
for i=1:numel(names)
    id=names{i}; P=TE.problem.(id);
    [family,model,globalOK,targetDim,replicate]=metadata(P,id);
    initialResidual=norm(P.funE(P.x)); % metadata only; solver counts its own initial evaluation
    jobs=randperm(numel(methods)*numel(factors));
    for job=jobs
        mi=mod(job-1,numel(methods))+1; fi=floor((job-1)/numel(methods))+1;
        label=methods{mi}; factor=factors(fi);
        if strcmpi(study,'frozen')
            switch label
                case {'PLS-S-A1','PLS-R'}, factor=2;
                case 'EG', factor=0.9;
                case 'OGDA', factor=0.49;
            end
        end
        tune=struct('L',P.L,'mu',factor/P.L,'s',factor/P.L,'Deltaangle',0.9,...
            'eta',1e-2,'ro',0.5,'zeta',1e-3,'betaMax',opts.betaMax,...
            'recordHistory',opts.recordHistory,'catchEvaluationErrors',true);
        if strcmpi(study,'frozen')&&strcmp(label,'PLS-S-A1')
            tune.zeta=0.9; tune.ro=1/3;
        end
        isClassical=any(strcmp(label,{'EG','OGDA','EAG','FOGDA'}));
        if isClassical
            tune.method=label; tune.alpha=50;
        else
            [tune.state,tune.angleGuard,tune.scaleGuard]=state_from_label(label);
        end
        [baselineRSS,memOK]=memory_begin(opts.measureMemory);
        t=tic;
        try
            if isClassical
                [~,~,info]=MonotoneSolvers(P.funE,P.x,st,tune);
            else
                [~,~,info]=DFSdir(P.funE,P.x,st,tune);
            end
        catch ME
            % An unexpected exception is a failed run, never a success.
            info=struct('nf',NaN,'iter',NaN,'qso',NaN,'bestResidual',NaN,...
                'success',false,'status',2,'error',['exception: ',ME.message],...
                'res',[],'evalNf',[]);
        end
        wall=toc(t); [peakRSS,memSource]=memory_end(memOK);
        row=row+1;
        R=struct('problem',string(id),'family',string(family),'model',string(model),...
            'globalGuarantee',globalOK,'dimension',P.dim,'targetDimension',targetDim,'replicate',replicate,...
            'method',string(label),'stepFactor',factor,'L',P.L,'initialResidual',initialResidual,...
            'tolerance',opts.tol,'nfBudget',opts.nfmax,'secondsBudget',opts.secmax,...
            'betaMax',opts.betaMax,'angleThreshold',tune.Deltaangle,'zeta',tune.zeta,...
            'rho',tune.eta,'gamma',1/tune.ro,'success',logical(info.success),'status',info.status,...
            'reason',string(info.error),'nf',info.nf,'iterations',info.iter,...
            'wallSeconds',wall,'finalResidual',info.qso,'bestResidual',info.bestResidual,...
            'baselineRSSMiB',baselineRSS,'peakRSSMiB',peakRSS,'memorySource',string(memSource),...
            'effectiveStep',NaN,'angleChecks',NaN,'angleViolations',NaN,'angleCorrections',NaN,...
            'angleFallbacks',NaN,'descentRestarts',NaN,'scaleChecks',NaN,'scaledUp',NaN,'scaledDown',NaN,...
            'coefficientRestarts',NaN,'curvatureShifts',NaN,'backtracks',NaN,'trials',NaN,...
            'minAcceptedStep',NaN,'maxAcceptedStep',NaN,'maxCancellationError',NaN);
        if isClassical
            if isfield(info,'effectiveStep'), R.effectiveStep=info.effectiveStep; end
        elseif isfield(info,'diagnostics')
            D=info.diagnostics;
            fields=intersect(fieldnames(R),fieldnames(D));
            for k=1:numel(fields), R.(fields{k})=D.(fields{k}); end
            if info.fixedStep, R.effectiveStep=min(1,0.9/(P.L+1e-2)); end
        end
        rows{row}=R;
        if opts.recordHistory
            histories{row,1}=struct('problem',id,'method',label,'stepFactor',factor,...
                'nf',info.evalNf,'residual',info.res);
        end
        fprintf('%s %-24s n=%d nf=%g residual=%.3e %s\n',id,label,P.dim,info.nf,info.qso,info.error);
    end
end
results=struct2table(vertcat(rows{:})); summary=paired_summary(results);
[folder,stem,~]=fileparts(outfile); if ~isempty(folder)&&~exist(folder,'dir'), mkdir(folder); end
if isempty(folder), folder=pwd; end
writetable(results,outfile);
writetable(summary,fullfile(folder,[stem,'_summary.csv']));
save(fullfile(folder,[stem,'.mat']),'results','summary','histories','opts','study','benchmarkFile');
end

function [state,angleGuard,scaleGuard]=state_from_label(label)
angleGuard=~endsWith(label,'-no-angle'); scaleGuard=~endsWith(label,'-no-scale');
label=strrep(strrep(label,'-no-angle',''),'-no-scale','');
if strcmp(label,'PLS-R'), state='R';
elseif strcmp(label,'PF-R'), state='R-F';
elseif startsWith(label,'PLS-S-'), state=label(7:end);
elseif startsWith(label,'PF-S-'), state=[label(6:end),'-F'];
else, error('Invalid projected method label.'); end
end

function [family,model,ok,targetDim,replicate]=metadata(P,id)
if isfield(P,'family'), family=P.family;
elseif contains(id,'robust_adversarial'), family='robust_adversarial';
elseif contains(id,'marl'), family='marl';
elseif contains(id,'gan'), family='gan';
else, family='unknown'; end
if isfield(P,'globalGuaranteed'), ok=P.globalGuaranteed;
else, ok=any(strcmp(family,{'marl','robust_adversarial'})); end
if isfield(P,'model'), model=P.model;
elseif ok, model='legacy_affine'; else, model='legacy_domain_or_unverified'; end
if isfield(P,'targetDim'), targetDim=P.targetDim; else, targetDim=NaN; end
if isfield(P,'replicate'), replicate=P.replicate; else, replicate=NaN; end
end

function T=paired_summary(R)
% Every method/configuration gets solved counts. Cost medians use exactly
% the common subset solved by all configurations in each family/size group.
keys=R.method+"|"+string(R.stepFactor);
sizeKeys=string(R.targetDimension);
sizeKeys(isnan(R.targetDimension))="standard";
groups=R.family+"|"+sizeKeys;
allGroups="all|"+sizeKeys;
U=unique([groups;allGroups],'stable');
rows=cell(numel(U)*numel(unique(keys)),1); j=0;
for g=1:numel(U)
    ix=groups==U(g)|allGroups==U(g); A=R(ix,:); K=keys(ix); configs=unique(K,'stable');
    groupFamily=A.family(1); if startsWith(U(g),"all|"), groupFamily="all"; end
    allProblems=unique(A.problem); common=allProblems;
    for c=1:numel(configs)
        solved=unique(A.problem(K==configs(c)&A.success));
        common=intersect(common,solved);
    end
    for c=1:numel(configs)
        B=A(K==configs(c),:); C=B(ismember(B.problem,common),:);
        j=j+1;
        rows{j}=struct('family',groupFamily,'targetDimension',B.targetDimension(1),...
            'method',B.method(1),'stepFactor',B.stepFactor(1),'nProblems',height(B),...
            'solved',sum(B.success),'budgetExhausted',sum(B.status==1),...
            'otherFailures',sum(B.status==2),'commonSolved',numel(common),...
            'medianNfCommon',finite_median(C.nf),'medianWallSecondsCommon',finite_median(C.wallSeconds),...
            'medianPeakRSSMiBCommon',finite_median(C.peakRSSMiB),...
            'medianFinalResidualAll',finite_median(B.finalResidual),...
            'angleCorrectionRate',safe_ratio(B.angleCorrections,B.angleChecks),...
            'scalingInterventionRate',safe_ratio(B.scaledUp+B.scaledDown,B.scaleChecks),...
            'coefficientRestarts',sum(B.coefficientRestarts,'omitnan'),...
            'backtracks',sum(B.backtracks,'omitnan'));
    end
end
T=struct2table(vertcat(rows{1:j}));
end
function m=finite_median(x)
x=x(isfinite(x)); if isempty(x), m=NaN; else, m=median(x); end
end
function r=safe_ratio(a,b)
ix=isfinite(a)&isfinite(b); den=sum(b(ix));
if den==0, r=NaN; else, r=sum(a(ix))/den; end
end

function [rss,ok]=memory_begin(enabled)
% Linux process-level RSS high-water mark, reset immediately before run.
% If reset or reporting is unavailable, return NaN rather than an estimate.
rss=NaN; ok=false;
if ~enabled||~isunix||ismac, return; end
[rss,~]=proc_memory();
fid=fopen('/proc/self/clear_refs','w'); if fid<0, return; end
try
    count=fprintf(fid,'5\n'); status=fclose(fid);
    ok=count==2&&status==0&&isfinite(rss);
catch
    try, fclose(fid); catch, end
end
end
function [peak,source]=memory_end(ok)
peak=NaN; source='unavailable'; if ~ok, return; end
[~,peak]=proc_memory();
if isfinite(peak), source='Linux VmHWM reset before solve'; end
end
function [rss,peak]=proc_memory()
rss=NaN; peak=NaN; fid=fopen('/proc/self/status','r'); if fid<0, return; end
cleanup=onCleanup(@()fclose(fid));
while true
    line=fgetl(fid); if ~ischar(line), break; end
    if startsWith(line,'VmRSS:')
        v=sscanf(line,'VmRSS: %f kB'); if ~isempty(v), rss=v/1024; end
    elseif startsWith(line,'VmHWM:')
        v=sscanf(line,'VmHWM: %f kB'); if ~isempty(v), peak=v/1024; end
    end
end
end
