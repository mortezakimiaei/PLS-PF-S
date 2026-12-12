function selftest_solvers
% Solver smoke tests.
count=0;
st=struct('nfmax',400,'accf',1e-8,'secmax',Inf,'prt',-1);
x0=[1;-0.5];
T=struct('L',1,'mu',0.48,'s',0.48,'state','R','recordHistory',true);
% Shared initial success and exact one-/two-evaluation budgets.
for cap=[1,2,400]
    st.nfmax=cap; count=0;
    [x,f,I]=DFSdir(@identity_count,x0,st,T);
    check(x,f,I,x,cap);
    if cap==400, assert(I.success,'PLS-R should solve identity test.'); end
    assert(I.nf==count);
    for name={'EG','OGDA','EAG','FOGDA'}
        count=0; T.method=name{1};
        [x,f,I]=MonotoneSolvers(@identity_count,x0,st,T);
        check(x,f,I,x,cap); assert(I.nf==count);
    end
end
count=0; st.nfmax=1;
[x,f,I]=DFSdir(@identity_count,zeros(2,1),st,T);
assert(I.success&&I.nf==1&&count==1&&f==0&&norm(x)==0);
% Exercise all manuscript directions on a monotone skew-symmetric system.
% A pure skew operator has s'*y=0 in exact arithmetic, testing the safeguard.
A=[0,1;-1,0]; st.nfmax=300;
states={'R','FR','PR','HS','DY','LS','DL','HZ','Z1','Z2','An1','An2','De',...
    'A1','A2','A3','A4','A5','A6','A7','A8'};
for fixed=[false,true]
    for j=1:numel(states)
        T.state=states{j}; if fixed, T.state=[T.state,'-F']; end
        count=0;
        [x,f,I]=DFSdir(@skew_count,x0,st,T);
        check(x,f,I,A*x,st.nfmax); assert(I.nf==count);
        assert(I.diagnostics.fixedDescentFailures==0,'Unexpected fixed descent failure.');
        if any(strcmp(states{j},{'Z1','Z2'}))
            assert(I.diagnostics.maxCancellationError<=1e-9,'Memory cancellation failed.');
        end
    end
end
% GAN surrogate: monotonicity and global Lipschitz bound outside probability box.
m=5; S=[eye(m-1);-ones(1,m-1)]; pdata=ones(m,1)/m; ustar=pdata(1:m-1);
E=@(x)[-0.5*S'*x(m:end);0.5*S*(x(1:m-1)-ustar)+pdata.*tanh(x(m:end)/2)];
L=sqrt(m)/2+max(pdata)/2;
assert(norm(E([ustar;zeros(m,1)]))<1e-12);
a=(1:2*m-1)'; b=-2*a;
de=E(a)-E(b); dx=a-b;
assert(de'*dx>=-1e-12&&norm(de)<=L*norm(dx)*(1+1e-12));
fprintf('All solver smoke tests passed.\n');
test_experiments;
    function E=identity_count(x)
        count=count+1; E=x;
    end
    function E=skew_count(x)
        count=count+1; E=A*x;
    end
end
function check(~,f,I,E,cap)
assert(I.nf<=cap&&I.nf>=1,'Evaluation budget exceeded.');
assert(abs(f-0.5*norm(E)^2)<=1e-10*max(1,f),'Returned residual merit inconsistent.');
assert(abs(I.qso-norm(E))<=1e-10*max(1,norm(E)),'Returned residual norm inconsistent.');
assert(numel(I.res)==I.nf&&isequal(I.evalNf(:),(1:I.nf)'),'Residual history not counted.');
assert(I.success==(I.qso<=I.accf),'Incorrect termination status.');
end

function test_experiments
folder=tempname;
mkdir(folder);
cleanup=onCleanup(@()rmdir(folder,'s'));
TE.nameAbbr={'ME1','ME2'};
P=struct('family','marl','model','affine','globalGuaranteed',true,...
    'dim',2,'targetDim',NaN,'replicate',NaN,'L',1,'x',zeros(2,1),...
    'funE',@(x)x);
TE.problem.ME1=P;
P.x=[1;-0.5];
TE.problem.ME2=P;
benchmark=fullfile(folder,'TE.mat');
save(benchmark,'TE');
opts=struct('nfmax',2,'secmax',Inf,'tol',sqrt(2e-5),...
    'recordHistory',true,'measureMemory',false);
studies={'frozen','comparison','ablation','scaling','tuning'};
nMethods=[4,46,6,8,4];
opts.stepFactors=0.48;
for j=1:numel(studies)
    outfile=fullfile(folder,[studies{j},'.csv']);
    [R,S]=runExperiments(benchmark,outfile,studies{j},opts);
    assert(height(R)==2*nMethods(j)&&height(S)==2*nMethods(j),...
        'Incorrect number of experiment or summary rows.');
    assert(all(isfinite(R.nf))&&all(R.nf>=1&R.nf<=opts.nfmax),...
        'Invalid experiment evaluation counts.');
    assert(all(R.success(R.problem=="ME1"))&&all(R.nf(R.problem=="ME1")==1),...
        'Initial-root experiments must succeed after one evaluation.');
    assert(all(R.success==(R.finalResidual<=opts.tol)),...
        'Inconsistent experiment success indicators.');
    assert(all(S.nProblems==2),'Incorrect summary problem counts.');
    assert(exist(outfile,'file')==2&&...
        exist(fullfile(folder,[studies{j},'_summary.csv']),'file')==2,...
        'Missing experiment output.');
    D=load(fullfile(folder,[studies{j},'.mat']),'histories');
    assert(numel(D.histories)==height(R),'Missing experiment histories.');
    for k=1:height(R)
        H=D.histories{k};
        assert(numel(H.nf)==R.nf(k)&&numel(H.residual)==R.nf(k),...
            'Incorrect experiment history length.');
    end
end
opts.problemIDs=1;
opts.methods={'EG'};
opts.recordHistory=false;
[R,S]=runExperiments(benchmark,fullfile(folder,'single.csv'),'frozen',opts);
assert(height(R)==1&&height(S)==2&&R.success&&R.nf==1,...
    'Single-run experiment or summary failed.');
fprintf('All experiment smoke tests passed.\n');
end
