function [x,f,info] = MonotoneSolvers(fun,x0,st,tune)
% Stand-alone EG, OGDA, EAG and FOGDA for unconstrained equations.
% The shared monitor counts every evaluation, including intermediate points.
% st.accf overrides tune.tol; the default is sqrt(2e-5), a residual norm.
if nargin<3||isempty(st), st=struct(); end
if nargin<4||isempty(tune), tune=struct(); end
if ~isfield(tune,'method'), tune.method='EG'; end
if ~isfield(tune,'s'), tune.s=1e-2; end
if ~isfield(tune,'maxit'), tune.maxit=Inf; end
if isfield(tune,'maxiter'), tune.maxit=min(tune.maxit,tune.maxiter); end
if isfield(tune,'maxfeval'), if isfield(st,'nfmax'), st.nfmax=min(st.nfmax,tune.maxfeval); else, st.nfmax=tune.maxfeval; end; end
if ~isfield(tune,'alpha'), tune.alpha=50; end
method=upper(char(tune.method)); s=tune.s; nominal=s;
assert(isfinite(s)&&s>0,'Invalid step size.');
switch method
    case 'EG', cap=0.99;
    case 'OGDA', cap=0.49;
    case 'EAG', cap=0.25;
    case 'FOGDA', cap=0.10;
    otherwise, error('Unknown method.');
end
% The caps below are the explicit experimental choices in the supplement.
if isfield(tune,'L')
    assert(isfinite(tune.L)&&tune.L>0,'Invalid Lipschitz constant.');
    s=min(s,cap/tune.L);
end
if strcmp(method,'FOGDA'), assert(tune.alpha>2&&isfinite(tune.alpha),'FOGDA alpha must exceed 2.'); end
x0=x0(:); x=x0;
mon=ResidualMonitor(st,tune);
[E,ok]=mon.eval(fun,x);
if ok&&~mon.stop()
    Eold=E; xprev=x; Ewprev=E;
    while ~mon.stop()&&mon.iter<tune.maxit
        k=mon.iter; % mathematical index starts at zero
        switch method
            case 'EG'
                w=x-s*E;
                [Ew,ok]=mon.eval(fun,w);
                if ~ok||mon.stop(), break; end
                xnew=x-s*Ew;
            case 'OGDA'
                if k==0, xnew=x-s*E; else, xnew=x-2*s*E+s*Eold; end
            case 'EAG'
                % Zero-based anchoring parameter.
                theta=1/(k+3);
                anchor=x+theta*(x0-x);
                w=anchor-s*E;
                [Ew,ok]=mon.eval(fun,w);
                if ~ok||mon.stop(), break; end
                xnew=anchor-s*Ew;
            case 'FOGDA'
                if k==0
                    xnew=x-s*E; % w_0=x_0, x_1=x_0-s E(x_0)
                else
                    a=tune.alpha;
                    theta=k/(k+a);
                    c1=a*s/(2*(k+a)); c2=(s/2)*(1+k/(k+a));
                    w=x+theta*(x-xprev)-c1*Ewprev;
                    [Ew,ok]=mon.eval(fun,w);
                    if ~ok||mon.stop(), break; end
                    xnew=w-c2*(Ew-Ewprev);
                    Ewprev=Ew;
                end
        end
        if any(~isfinite(xnew)), mon.fail('nonfinite iterate'); break; end
        if isequal(xnew,x)&&~strcmp(method,'FOGDA')&&~strcmp(method,'EAG')
            mon.fail('iterate stagnation'); break
        end
        [Enew,ok]=mon.eval(fun,xnew);
        if ~ok, break; end
        Eold=E; xprev=x; x=xnew; E=Enew; mon.completed();
    end
end
[x,f,info]=mon.finish(x0);
info.method=method; info.nominalStep=nominal; info.effectiveStep=s;
info.alpha=tune.alpha; info.parameters=tune;
end
