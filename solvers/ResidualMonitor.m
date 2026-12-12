classdef ResidualMonitor < handle
    % Common stopping rule and residual-evaluation accounting.
    properties (SetAccess=private)
        nf = 0
        iter = 0
        tol
        nfmax
        secmax
        prt
        history
        catchErrors
        clock
        lastX = []
        lastE = []
        bestX = []
        bestResidual = Inf
        res = []
        evalNf = []
        reason = ''
    end
    methods
        function obj = ResidualMonitor(st,tune)
            if nargin < 1 || isempty(st), st=struct(); end
            if nargin < 2 || isempty(tune), tune=struct(); end
            obj.tol = sqrt(2e-5);
            if isfield(tune,'tol') && isfinite(tune.tol) && tune.tol>=0
                obj.tol=tune.tol;
            end
            if isfield(st,'accf'), obj.tol=st.accf; end
            obj.nfmax=Inf; if isfield(st,'nfmax'), obj.nfmax=st.nfmax; end
            obj.secmax=Inf; if isfield(st,'secmax'), obj.secmax=st.secmax; end
            obj.prt=-1; if isfield(st,'prt'), obj.prt=st.prt; end
            obj.history=true; obj.catchErrors=true;
            if isfield(tune,'catchEvaluationErrors'), obj.catchErrors=logical(tune.catchEvaluationErrors); end
            if isfield(tune,'recordHistory'), obj.history=logical(tune.recordHistory); end
            assert(isscalar(obj.tol)&&isfinite(obj.tol)&&obj.tol>=0,'Invalid residual tolerance.');
            assert(isscalar(obj.nfmax)&&obj.nfmax>=1&&(isinf(obj.nfmax)||obj.nfmax==floor(obj.nfmax)), 'nfmax must be a positive integer or Inf.');
            assert(isscalar(obj.secmax)&&obj.secmax>=0,'Invalid time budget.');
            obj.clock=tic;
        end
        function tf=stop(obj)
            if isempty(obj.reason)
                if obj.nf>=obj.nfmax
                    obj.reason='nfmax reached';
                elseif toc(obj.clock)>=obj.secmax
                    obj.reason='secmax reached';
                end
            end
            tf=~isempty(obj.reason);
        end
        function [E,ok]=eval(obj,fun,x)
            E=[]; ok=false;
            if obj.stop(), return; end
            if ~isreal(x)||any(~isfinite(x)), obj.fail('nonfinite trial point'); return; end
            obj.nf=obj.nf+1; % count every attempted call, including trial points
            try
                E=fun(x); E=E(:);
                if numel(E)~=numel(x), error('Residual dimension mismatch.'); end
            catch ME
                if ~obj.catchErrors, rethrow(ME); end
                obj.fail(['operator error: ',ME.message]); return
            end
            obj.lastX=x(:); obj.lastE=E;
            r=norm(E);
            if obj.history
                obj.res(end+1,1)=r;
                obj.evalNf(end+1,1)=obj.nf;
            end
            if isreal(E)&&all(isfinite(E))&&isfinite(r)
                if r<obj.bestResidual
                    obj.bestX=obj.lastX; obj.bestResidual=r;
                end
                if r<=obj.tol, obj.reason='accuracy reached'; end
                ok=true;
            else
                obj.reason='nonfinite residual';
            end
            if obj.prt>=1, fprintf('nf=%d, norm(E)=%.8e\n',obj.nf,r); end
            obj.stop(); % success at the final allowed evaluation has priority
        end
        function completed(obj)
            obj.iter=obj.iter+1;
        end
        function fail(obj,reason)
            if isempty(obj.reason), obj.reason=reason; end
        end
        function [x,f,info]=finish(obj,x0)
            x=obj.lastX;
            if isempty(x), x=x0(:); end
            if isempty(obj.lastE)||~isreal(obj.lastE)||any(~isfinite(obj.lastE)), r=Inf;
            else, r=norm(obj.lastE); end
            f=0.5*r^2;
            if isempty(obj.reason), obj.reason='maxit reached'; end
            info=struct('iter',obj.iter,'nf',obj.nf,'qso',r,'sec',toc(obj.clock),...
                'accf',obj.tol,'nfmax',obj.nfmax,'secmax',obj.secmax,'prt',obj.prt,...
                'done',true,'error',obj.reason,'res',obj.res,'evalNf',obj.evalNf,...
                'bestX',obj.bestX,'bestResidual',obj.bestResidual,...
                'bestf',0.5*obj.bestResidual^2,'status',2,'success',false);
            if strcmp(obj.reason,'accuracy reached'), info.status=0; info.success=true;
            elseif strcmp(obj.reason,'nfmax reached'), info.status=1; end
        end
    end
end
