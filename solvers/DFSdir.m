function [x,f,info]=DFSdir(fun,x,low,upp,st,tune)
% Exact-projection PLS-S / PF-S for unconstrained monotone equations.
% Compatible with DFSdir(fun,x,st,tune) and the original six-argument call.
% p: angle-corrected direction stored for memory; d: scaled trial direction.
% state='R' or 'R-F' gives the negative-residual baseline.
% Options angleGuard/scaleGuard are for LINE-SEARCH ablation only.
if nargin==4
    tune=upp; st=low; low=-inf(size(x)); upp=inf(size(x));
elseif nargin~=6
    error('Use DFSdir(fun,x,st,tune) or DFSdir(fun,x,low,upp,st,tune).');
end
assert(isa(fun,'function_handle'),'fun must be a residual function handle.');
x=x(:); x0=x;
assert(all(isinf(low(:))&low(:)<0)&&all(isinf(upp(:))&upp(:)>0),...
    'This paper studies unconstrained equations; finite clipping changes the projection rule.');
if isempty(tune), tune=struct(); end
if isempty(st), st=struct(); end
tune=defaults(tune,struct('ro',0.5,'eta',1e-2,'mu',0.01,'zeta',1e-3,...
    'Deltaangle',0.9,'state','FR','projType','exact','betaMax',1e3,...
    'denomTol',1e-12,'curvShift',1,'angleGuard',true,'scaleGuard',true,...
    'maxit',Inf,'recordHistory',true));
if isfield(tune,'maxiter'), tune.maxit=min(tune.maxit,tune.maxiter); end
if isfield(tune,'maxfeval'), if isfield(st,'nfmax'), st.nfmax=min(st.nfmax,tune.maxfeval); else, st.nfmax=tune.maxfeval; end; end
assert(strcmpi(tune.projType,'exact'),'Only exact projection is supported.');
state=upper(char(tune.state)); fixed=endsWith(state,'-F');
if fixed, state=state(1:end-2); end
valid={'R','FR','PR','HS','DY','LS','DL','HZ','3PR','3HS','Z1','Z2','DE','AN1','AN2','A1','A2','A3','A4','A5','A6','A7','A8'};
assert(any(strcmp(state,valid)),'Unknown subspace state.');
assert(tune.ro>0&&tune.ro<1&&tune.eta>0&&tune.eta<1&&...
    tune.zeta>0&&tune.zeta<1&&tune.Deltaangle>0&&tune.Deltaangle<1&&...
    isfinite(tune.mu)&&tune.mu>0&&isfinite(tune.betaMax)&&tune.betaMax>0&&...
    tune.denomTol>=0&&tune.curvShift>0,'Invalid solver parameters.');
if fixed
    assert(isfield(tune,'L')&&isfinite(tune.L)&&tune.L>0,'PF-S requires L.');
    assert(tune.angleGuard&&tune.scaleGuard,'Safeguard ablations are line-search only.');
    alphaMax=min(1,tune.Deltaangle/(tune.L+tune.eta));
    if ~isfield(tune,'alpha'), tune.alpha=alphaMax; end
    assert(tune.alpha>0&&tune.alpha<=alphaMax*(1+10*eps),'Inadmissible fixed step.');
end
mon=ResidualMonitor(st,tune);
D=struct('trials',0,'backtracks',0,'angleChecks',0,'angleViolations',0,...
    'angleCorrections',0,'angleFallbacks',0,'scaleChecks',0,'scaledDown',0,...
    'scaledUp',0,'curvatureShifts',0,'coefficientRestarts',0,'zeroRestarts',0,...
    'descentRestarts',0,'fixedDescentFailures',0,'maxScalingFactor',1,...
    'acceptedSteps',0,'minAcceptedStep',Inf,'maxAcceptedStep',0,...
    'cancellationChecks',0,'maxCancellationError',0);
[E,ok]=mon.eval(fun,x);
if ok&&~mon.stop()
    p=-E; d=p;
    while ~mon.stop()&&mon.iter<tune.maxit
        % Step S1: accepted trial point; cache its residual.
        if fixed, mu=tune.alpha; else, mu=tune.mu; end
        nd=norm(d);
        accepted=false;
        while ~mon.stop()
            trial=x+mu*d;
            if any(~isfinite(trial))||isequal(trial,x)
                mon.fail('trial overflow or stagnation'); break
            end
            [Et,ok]=mon.eval(fun,trial); D.trials=D.trials+1;
            if ~ok||mon.stop(), break; end
            % Divide by ||d|| to avoid squaring a potentially large norm.
            lhs=(d/nd)'*Et; rhs=-tune.eta*mu*nd;
            if lhs<=rhs+16*eps*max(abs(lhs),abs(rhs)) && lhs<0
                accepted=true; break
            end
            if fixed
                D.fixedDescentFailures=D.fixedDescentFailures+1;
                mon.fail('fixed-step descent failed'); break
            end
            D.backtracks=D.backtracks+1; mu=mu*tune.ro;
            if mu==0||~isfinite(mu), mon.fail('backtracking stagnation'); break; end
        end
        if ~accepted||mon.stop(), break; end
        D.acceptedSteps=D.acceptedSteps+1;
        D.minAcceptedStep=min(D.minAcceptedStep,mu);
        D.maxAcceptedStep=max(D.maxAcceptedStep,mu);
        % Step S3: exact half-space projection (no extra residual call).
        ne=norm(Et); u=Et/ne;
        step=mu*(d'*u);
        xnew=x+step*u;
        if any(~isfinite(xnew))||isequal(xnew,x)
            mon.fail('projection overflow or stagnation'); break
        end
        % Memory vectors use the OLD iterate and the ACCEPTED TRIAL residual.
        Eold=E; pold=p; s=mu*d; y=Et-Eold;
        [Enew,ok]=mon.eval(fun,xnew);
        if ~ok, break; end
        x=xnew; E=Enew; mon.completed();
        if mon.stop()||mon.iter>=tune.maxit, break; end
        % Step S5: construct candidate; safeguard coefficients jointly.
        [q,D]=candidate(state,E,Eold,pold,s,y,tune,D);
        [p,d,D]=correct_and_scale(q,E,tune,D);
    end
end
[x,f,info]=mon.finish(x0);
if D.acceptedSteps==0, D.minAcceptedStep=NaN; D.maxAcceptedStep=NaN; end
info.diagnostics=D; info.state=state; info.fixedStep=fixed;
info.parameters=tune;
end

function [q,D]=candidate(state,E,Eold,p,s,y,T,D)
q=-E; h=Eold;
if strcmp(state,'R'), return; end
% A single safeguarded y is used in numerators, denominators and memory.
needsCurv=any(strcmp(state,{'HS','DY','HZ','DL','3HS','Z2','DE','AN1','AN2',...
    'A1','A2','A3','A4','A5','A6','A7','A8'}));
if needsCurv&&bad_dot(y,s,T.denomTol)
    y=y+T.curvShift*s; D.curvatureShifts=D.curvatureShifts+1;
end
if needsCurv&&(bad_dot(y,p,T.denomTol)||bad_dot(y,s,T.denomTol))
    D.coefficientRestarts=D.coefficientRestarts+1; return
end
rr=Eold'*Eold; r2=E'*E; yp=y'*p; ys=y'*s;
b=[]; V=[];
switch state
    case 'FR', b=r2/rr; V=p;
    case 'PR', b=(y'*E)/rr; V=p;
    case 'HS', b=(y'*E)/yp; V=p;
    case 'DY', b=r2/yp; V=p;
    case 'LS'
        if bad_dot(Eold,p,T.denomTol), D.coefficientRestarts=D.coefficientRestarts+1; return; end
        b=-(E'*y)/(Eold'*p); V=p;
    case 'DL'
        b=(E'*(y-0.1*p))/yp; V=p;
    case 'HZ'
        b=(E'*(y-2*(norm(y)^2/yp)*p))/yp; V=p;
    case {'3PR','Z1','3HS','Z2'}
        if any(strcmp(state,{'3PR','Z1'})), den=rr; else, den=yp; end
        b=[(y'*E)/den; -(p'*E)/den]; V=[p,y];
    case {'DE','AN1','AN2'}
        phi=norm(y)^2/ys;
        switch state
            case 'DE', mult=1-min(1,phi);
            case 'AN1', mult=1+phi;
            case 'AN2', mult=1+2*phi;
        end
        b3=-(s'*E)/ys; b4=mult*b3+(y'*E)/ys;
        b=[b3;b4]; V=[y,s];
    otherwise % A1--A8: HZ-type beta
        if bad_dot(E,h,T.denomTol), D.coefficientRestarts=D.coefficientRestarts+1; return; end
        beta=(E'*(y-2*(norm(y)^2/yp)*p))/yp;
        Re=(E'*p)/(norm(Eold)*norm(p));
        switch state
            case 'A1', g=1-0.8*abs(beta*Re);
            case 'A2', g=1+0.8*abs(beta*Re);
            case 'A3', g=1-0.8*beta*Re;
            case 'A4', g=1+0.8*beta*Re;
            case 'A5', g=1-0.8*abs(Re);
            case 'A6', g=1+0.8*abs(Re);
            case 'A7', g=1-0.8*Re;
            case 'A8', g=1+0.8*Re;
        end
        if ~isfinite(g)||~isfinite(beta), D.coefficientRestarts=D.coefficientRestarts+1; return; end
        gamma=max(0.01,min(100,g));
        b5=-((gamma-1)*r2+beta*(E'*p))/(E'*h);
        b=[beta;b5]; V=[p,h];
end
% Finite, meaningful bound; simultaneous restart preserves Z1/Z2 cancellation.
if any(~isfinite(b))||any(abs(b)>T.betaMax)
    D.coefficientRestarts=D.coefficientRestarts+1; return
end
q=-E+V*b;
if any(~isfinite(q))||norm(q)==0||~isfinite(norm(q))
    q=-E; D.zeroRestarts=D.zeroRestarts+1;
end
if any(strcmp(state,{'3PR','Z1','3HS','Z2'}))
    D.cancellationChecks=D.cancellationChecks+1;
    er=abs(E'*(q+E))/max(realmin,norm(E)*max(norm(q),norm(E)));
    D.maxCancellationError=max(D.maxCancellationError,er);
end
end

function tf=bad_dot(a,b,tol)
na=norm(a); nb=norm(b); den=a'*b;
tf=~isfinite(den)||na==0||nb==0||~isfinite(na)||~isfinite(nb);
if ~tf, tf=abs((a/na)'*(b/nb))<=tol||den==0; end
end

function [p,d,D]=correct_and_scale(q,E,T,D)
r=norm(E); nq=norm(q); p=q;
if nq==0||~isfinite(nq)||any(~isfinite(q))
    p=-E; nq=r; D.zeroRestarts=D.zeroRestarts+1;
end
cosine=max(-1,min(1,(p/nq)'*(E/r)));
D.angleChecks=D.angleChecks+1;
if cosine>-T.Deltaangle, D.angleViolations=D.angleViolations+1; end
if T.angleGuard&&cosine>-T.Deltaangle
    % Equivalent normalized form of w and t in the paper.
    a=max(0,1-cosine^2); D.angleCorrections=D.angleCorrections+1;
    if a==0
        p=-E; D.angleFallbacks=D.angleFallbacks+1;
    else
        tScaled=cosine+T.Deltaangle*sqrt(a/(1-T.Deltaangle^2));
        p=nq*(p/nq-tScaled*(E/r));
        np=norm(p);
        if np==0||~isfinite(np)||any(~isfinite(p))||...
                (p/np)'*(E/r)>-T.Deltaangle+32*eps
            p=-E; D.angleFallbacks=D.angleFallbacks+1;
        end
    end
elseif ~T.angleGuard&&cosine>=0
    % Even ablation must use a descent direction for the line search.
    p=-E; D.descentRestarts=D.descentRestarts+1;
end
np=norm(p); D.scaleChecks=D.scaleChecks+1;
if T.scaleGuard
    target=median([T.zeta*r,np,r]); factor=target/np;
    if target<np, D.scaledDown=D.scaledDown+1; elseif target>np, D.scaledUp=D.scaledUp+1; end
    D.maxScalingFactor=max(D.maxScalingFactor,factor);
    d=target*(p/np);
else
    d=p;
end
if norm(d)==0||any(~isfinite(d)), p=-E; d=p; D.zeroRestarts=D.zeroRestarts+1; end
end

function s=defaults(s,def)
fn=fieldnames(def); for j=1:numel(fn), if ~isfield(s,fn{j}), s.(fn{j})=def.(fn{j}); end; end
end
