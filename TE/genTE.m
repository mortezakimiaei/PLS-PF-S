function TE = genTE(mode,tefile,ganModel,reps,seed)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% genTE.m
% -------------------------------------------------------------------------
% Monotone-equation benchmarks derived directly from the three examples:
%
%   (1) Multi-Agent Reinforcement Learning (MARL)
%   (2) Robust Adversarial Learning
%   (3) Generative Adversarial Networks (GANs)
%
% MARL and RAL retain the original affine operators. The default GAN
% is a globally monotone categorical/logistic surrogate, matching the
% original operator and its Jacobian at the known equilibrium. The
% original categorical GAN is available as 'legacy' (domain-only).
% genTE('standard','TE.mat','global') : 100 seeded small tests
% genTE('scaling','TE_scalability.mat','global',3) : balanced large tests
% genTE('standard','TE_validation_2027.mat','global',3,2027) : validation set
% genTE('standard','TE_legacy.mat','legacy') : original model option
% P.low/P.upp bound INITIALIZATION only; all solves are unconstrained.
%
% Every problem stores
%
%   P.funE    monotone equation operator
%   P.funf    original application objective Phi
%   P.resf    residual merit 0.5*||E(x)||^2
%   P.L       Lipschitz constant / valid Lipschitz upper bound
%   P.x       initial point
%   P.xstar   known equilibrium/root
%   P.low     simple componentwise lower bounds
%   P.upp     simple componentwise upper bounds
%
% Policy/probability parameterizations below use m-1 free coordinates:
%
%       prob = [y ; 1-sum(y)].
%
% The componentwise upper bound 1/(m-1) guarantees that the final
% probability is nonnegative. Initial points in these boxes are feasible.
% Unconstrained trial points need not represent probability distributions.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

if nargin<1||isempty(mode), mode='standard'; end
if nargin<2||isempty(tefile)
    if strcmpi(mode,'scaling'), tefile='TE_scalability.mat';
    else, tefile='TE.mat'; end
end
if nargin<3||isempty(ganModel), ganModel='global'; end
if nargin<4||isempty(reps), reps=3; end
assert(any(strcmpi(mode,{'standard','scaling'})),'Unknown benchmark mode.');
assert(any(strcmpi(ganModel,{'global','legacy'})),'Unknown GAN model.');
assert(reps>=1&&reps==floor(reps),'reps must be a positive integer.');
scaling=strcmpi(mode,'scaling');
if nargin<5||isempty(seed), seed=42+double(scaling); end
assert(isscalar(seed)&&isfinite(seed)&&seed>=0&&seed==floor(seed)&&seed<=2^32-1, ...
    'Invalid random seed.');
if scaling&&strcmpi(ganModel,'legacy')
    error('Scalability study requires globally monotone models.');
end
sizes=[100,200,500,1000];
Nproblems=100;
if scaling, Nproblems=3*numel(sizes)*reps; end
rng(seed,'twister');
if exist(tefile,'file'), error('Refusing to overwrite %s; choose a fresh filename.',tefile); end
TEMEpath=fileparts(tefile); if isempty(TEMEpath), TEMEpath=pwd; end
fprintf('\n=== Generating benchmark (%s, GAN=%s) ===\n\n',mode,ganModel);

TE.problem = struct();

nameList = cell(1,Nproblems);
abbrList = cell(1,Nproblems);
dimList  = cell(1,Nproblems);

families = {'marl','robust_adversarial','gan'};

for i = 1:Nproblems

    family  = families{randi(3)};
    variant = randi(4);

    P = struct();
    targetDim=NaN; replicate=NaN;
    if scaling
        family=families{mod(i-1,3)+1};
        targetDim=sizes(floor((i-1)/(3*reps))+1);
        replicate=mod(floor((i-1)/3),reps)+1;
        variant=3; % fixed difficulty parameters across dimensions
    end
    P.family=family; P.targetDim=targetDim; P.replicate=replicate;
    P.globalGuaranteed=true; P.model='affine';

    switch family

        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % 1. MULTI-AGENT REINFORCEMENT LEARNING
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        %
        % Exact special case of
        %
        %   min_{pi1 in Pi1} max_{pi2 in Pi2}
        %
        %       Phi(pi1,pi2)
        %       = E_{pi1,pi2}[ sum_{t=0}^\infty gamma^t r_t ].
        %
        % We use a one-state discounted two-player zero-sum Markov game.
        % The single state transitions to itself with probability one.
        % Therefore, for stationary mixed policies p and q,
        %
        %   Phi(p,q) = (1/(1-gamma)) p' Rstage q.
        %
        % We choose
        %
        %   Rstage = (1-gamma) R,
        %
        % so that
        %
        %   Phi(p,q) = p' R q.
        %
        % R is constructed so that the uniform mixed policies are a Nash
        % equilibrium:
        %
        %       R*1 = 0,    R'*1 = 0.
        %
        % Policies are represented by m-1 free coordinates:
        %
        %       p = [u ; 1-sum(u)],
        %       q = [v ; 1-sum(v)].
        %
        % Hence x=(u,v) is exactly the joint policy parameter.
        %
        % Phi is bilinear, hence convex in u and concave in v.  Therefore
        %
        %       E = [grad_u Phi ; -grad_v Phi]
        %
        % is monotone (in fact its Jacobian is skew-symmetric).
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

        case 'marl'

            switch variant
                case 1
                    m = randi([5,10]);
                    gamma = 0.90;
                    condLevel = 2;

                case 2
                    m = randi([8,15]);
                    gamma = 0.95;
                    condLevel = 5;

                case 3
                    m = randi([12,20]);
                    gamma = 0.98;
                    condLevel = 20;

                case 4
                    m = randi([18,30]);
                    gamma = 0.99;
                    condLevel = 100;
            end

            if scaling, m=targetDim/2+1; end

            % Basis for the tangent space orthogonal to the all-ones vector.
            Q = null(ones(1,m));

            % Build a full-rank interaction on that tangent space.
            [U0,~,V0] = svd(randn(m-1,m-1),'econ');

            sval = logspace(0,-log10(condLevel),m-1);

            R = Q*U0*diag(sval)*V0'*Q';

            % Numerical cleanup of row/column sums.
            J = eye(m) - ones(m)/m;
            R = J*R*J;

            % Actual one-step reward matrix of the Markov game.
            Rstage = (1-gamma)*R;

            % Reduced policy map p = e_m + S*u.
            %
            % S = [ I
            %      -1' ].
            S = [eye(m-1); -ones(1,m-1)];
            eLast = [zeros(m-1,1);1];

            ustar = ones(m-1,1)/m;
            vstar = ones(m-1,1)/m;

            % Reduced bilinear coupling.
            C = S'*R*S;

            % Constant terms generated by the reduced probability map.
            cu = S'*R*eLast;
            cv = -S'*R'*eLast;

            % Jacobian:
            %
            %       M = [ 0   C
            %            -C'  0 ].
            %
            % Therefore the exact Lipschitz constant is ||C||_2.
            L = norm(C,2);

            P.variant = sprintf('discounted_markov_v%d',variant);

            P.gamma   = gamma;
            P.R       = R;
            P.Rstage  = Rstage;
            P.S       = S;
            P.eLast   = eLast;
            P.nActions = m;

            P.dim   = 2*(m-1);
            P.xstar = [ustar;vstar];

            % These box bounds imply valid mixed policies:
            % u>=0 and sum(u)<=1, likewise v.
            ub = 1/(m-1);

            P.low = zeros(P.dim,1);
            P.upp = ub*ones(P.dim,1);

            P.L = max(L,eps);

            % Self-contained handles: TE.mat must not depend on local
            % subfunctions after loading.
            rr = m-1;

            Efun = @(x) [ ...
                S'*(R*(eLast + S*x(rr+1:2*rr))); ...
               -S'*(R'*(eLast + S*x(1:rr))) ];

            Ffun = @(x) ...
                ((eLast + S*x(1:rr))' * ...
                 (Rstage*(eLast + S*x(rr+1:2*rr))))/(1-gamma);

            P.funE = Efun;
            P.funf = Ffun;
            P.resf = @(x) 0.5*sum(Efun(x).^2);

            % Choose a genuinely nontrivial feasible initial point.
            % Do not initialize artificially close to the equilibrium.
            if scaling
                P.x=P.low+rand(P.dim,1).*(P.upp-P.low);
            else
                P.x=choose_initial_point(P.funE,P.low,P.upp,1e-2,1.0);
            end


        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % 2. ROBUST ADVERSARIAL LEARNING
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        %
        % Exact special case of
        %
        %   min_{theta in Theta}
        %       sum_{j=1}^n max_{|delta_j| <= epsilon}
        %       Phi_j(theta,delta_j).
        %
        % Since delta_j is scalar, |delta_j|<=epsilon is exactly a
        % one-dimensional Euclidean-ball constraint.
        %
        % Let e = theta-thetaStar.  For sample j define
        %
        %   Phi_j(theta,delta_j)
        %      = (1/(2n)) (a_j' e)^2
        %        + (1/n) delta_j b_j' e
        %        - (eta_j/(2n)) delta_j^2.
        %
        % Thus the full adversarial objective is
        %
        %   Phi(theta,delta)
        %      = (1/(2n)) ||A e||^2
        %        + (1/n) e' B delta
        %        - (1/(2n)) sum_j eta_j delta_j^2.
        %
        % It is convex in theta and concave in every delta_j.
        %
        % The corresponding saddle operator is
        %
        % E = [ (A'A/n)e + (B/n)delta ;
        %       (eta/n).*delta - (B'/n)e ].
        %
        % Its symmetric Jacobian part is
        %
        %       diag(A'A/n, diag(eta/n)) >= 0,
        %
        % hence E is monotone.  Rank-deficient variants are monotone but
        % not strongly monotone, matching the discussion in the paper.
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

        case 'robust_adversarial'

            switch variant
                case 1
                    p = randi([10,20]);
                    n = randi([30,50]);
                    epsilon = 0.25;
                    etaBase = 0.50;
                    rankMode = 'full';

                case 2
                    p = randi([25,40]);
                    n = randi([15,24]);
                    epsilon = 0.50;
                    etaBase = 0.20;
                    rankMode = 'deficient';

                case 3
                    p = randi([40,60]);
                    n = randi([20,35]);
                    epsilon = 0.75;
                    etaBase = 0.05;
                    rankMode = 'deficient';

                case 4
                    p = randi([60,90]);
                    n = randi([25,45]);
                    epsilon = 1.00;
                    etaBase = 0.01;
                    rankMode = 'deficient';
            end

            if scaling, n=max(1,floor(targetDim/3)); p=targetDim-n; end

            if strcmp(rankMode,'full')
                A = randn(n,p)/sqrt(p);
                while rank(A) < p
                    A = randn(n,p)/sqrt(p);
                end
            else
                A = randn(n,p)/sqrt(p);
                % Here n<p by construction, so A'A is singular.
            end

            B = randn(p,n)/sqrt(p);

            eta = etaBase*(0.75 + 0.5*rand(n,1));

            thetaStar = 0.2*randn(p,1);

            H = (A'*A)/n;
            Bn = B/n;
            D = diag(eta/n);

            M = [H, Bn; -Bn', D];

            P.variant = sprintf('adversarial_v%d',variant);

            P.A         = A;
            P.B         = B;
            P.eta       = eta;
            P.epsilon   = epsilon;
            P.thetaStar = thetaStar;
            P.nTheta    = p;
            P.nSamples  = n;

            P.dim   = p+n;
            P.xstar = [thetaStar;zeros(n,1)];

            % Theta is chosen as a concrete box parameter set containing
            % thetaStar; each adversarial variable has the exact radius
            % |delta_j| <= epsilon.
            thetaBound = max(2,2*max(abs(thetaStar))+1);

            P.low = [-thetaBound*ones(p,1); ...
                     -epsilon*ones(n,1)];

            P.upp = [ thetaBound*ones(p,1); ...
                      epsilon*ones(n,1)];

            P.L = max(norm(M,2),eps);

            % Self-contained handles.
            pp = p;
            nn = n;

            Efun = @(x) [ ...
                (A'*(A*(x(1:pp)-thetaStar)) + ...
                 B*x(pp+1:pp+nn))/nn; ...
                (eta.*x(pp+1:pp+nn) - ...
                 B'*(x(1:pp)-thetaStar))/nn ];

            Ffun = @(x) ...
                0.5*sum((A*(x(1:pp)-thetaStar)).^2)/nn + ...
                ((x(1:pp)-thetaStar)' * ...
                 (B*x(pp+1:pp+nn)))/nn - ...
                0.5*sum(eta.*x(pp+1:pp+nn).^2)/nn;

            P.funE = Efun;
            P.funf = Ffun;
            P.resf = @(x) 0.5*sum(Efun(x).^2);

            % Choose a genuinely nontrivial feasible initial point.
            if scaling
                P.x=P.low+rand(P.dim,1).*(P.upp-P.low);
            else
                P.x=choose_initial_point(P.funE,P.low,P.upp,1e-2,1.0);
            end


        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        % 3. GENERATIVE ADVERSARIAL NETWORKS
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
        %
        % Legacy categorical GAN objective (global surrogate defined below)
        %
        %   min_{theta_G} max_{theta_D}
        %
        %   Phi(theta_G,theta_D)
        %     = E_{xi~pdata}[log D_thetaD(xi)]
        %       + E_{z~pz}[log(1-D_thetaD(G_thetaG(z)))].
        %
        % We use a finite categorical data space with m outcomes.
        %
        % Generator:
        %   theta_G=u contains the first m-1 probabilities and
        %
        %       p_G(u) = [u ; 1-sum(u)].
        %
        % This is a genuine categorical generator distribution.  It can
        % equivalently be realized by inverse-CDF sampling from z~U(0,1).
        %
        % Discriminator:
        %
        %       D_d(j) = sigmoid(d_j),
        %
        % with d in R^m.
        %
        % Therefore the GAN objective is EXACTLY
        %
        %   Phi(u,d)
        %     = sum_j pdata_j log(sigmoid(d_j))
        %       + sum_j pG_j(u) log(1-sigmoid(d_j)).
        %
        % This is linear (hence convex) in u and concave in d whenever
        % pG(u) is a probability distribution.
        %
        % Consequently
        %
        %       E = [grad_u Phi ; -grad_d Phi]
        %
        % is monotone on Theta_G x Theta_D.
        %
        % The exact equilibrium is
        %
        %       pG = pdata,     d = 0,
        %
        % i.e. D=1/2 everywhere.
        %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

        case 'gan'

            switch variant
                case 1
                    m = randi([5,10]);
                    dBound = 6;
                    spread = 0.02;

                case 2
                    m = randi([8,15]);
                    dBound = 8;
                    spread = 0.015;

                case 3
                    m = randi([12,20]);
                    dBound = 10;
                    spread = 0.010;

                case 4
                    m = randi([18,30]);
                    dBound = 12;
                    spread = 0.005;
            end

            if scaling, m=targetDim/2; end % GAN dimension = targetDim-1 (odd)

            % Generate pdata directly inside the feasible categorical
            % generator box.  Do NOT use a shrinking while-loop here:
            % for m >= 20, the old condition
            %
            %       1/m < 0.95/(m-1)
            %
            % is false even at the uniform distribution, so that loop
            % could never terminate.
            %
            % We instead perturb the uniform distribution in a zero-sum
            % direction and scale the perturbation analytically so that
            %
            %   pdata_j >= pmin
            %   pdata_j <= pmax,  j=1,...,m-1,
            %
            % while sum(pdata)=1 exactly.

            ub   = 1/(m-1);
            pmin = 0.25/m;
            pmax = 0.99*ub;
            % For large m, 0.99/(m-1) can be <= 1/m. Keep a strict margin.
            if pmax<=1/m, pmax=1/m+0.9*(ub-1/m); end

            base = ones(m,1)/m;

            z = randn(m,1);
            z = z - mean(z);

            % Desired perturbation magnitude.
            z = spread*z/max(1,norm(z,inf));

            % Compute the largest feasible scaling alpha in [0,1].
            alpha = 1.0;

            for jj = 1:m

                if z(jj) < 0
                    alpha = min(alpha, ...
                        (base(jj)-pmin)/(-z(jj)));
                end

                % Only the first m-1 probabilities are represented as
                % free generator coordinates and therefore need the upper
                % box bound pmax.  The last probability is determined by
                % normalization.
                if jj <= m-1 && z(jj) > 0
                    alpha = min(alpha, ...
                        (pmax-base(jj))/z(jj));
                end
            end

            alpha = max(0,min(1,0.95*alpha));

            pdata = base + alpha*z;

            % Numerical cleanup while preserving the simplex.
            pdata = max(pdata,pmin);
            pdata = pdata/sum(pdata);

            % Final deterministic safety check.
            if any(pdata <= 0) || ...
               any(pdata(1:m-1) >= ub) || ...
               abs(sum(pdata)-1) > 1e-12
                error('Failed to construct a feasible pdata.');
            end

            S = [eye(m-1); -ones(1,m-1)];
            eLast = [zeros(m-1,1);1];

            ustar = pdata(1:m-1);
            dstar = zeros(m,1);

            P.variant = sprintf('standard_log_gan_v%d',variant);

            P.pdata   = pdata;
            P.S       = S;
            P.eLast   = eLast;
            P.nData   = m;

            P.dim   = (m-1)+m;
            P.xstar = [ustar;dstar];

            % Generator box guarantees a valid categorical distribution.
            P.low = [zeros(m-1,1); ...
                     -dBound*ones(m,1)];

            P.upp = [ub*ones(m-1,1); ...
                      dBound*ones(m,1)];

            % Jacobian structure:
            %
            % J = [ 0              -S'*diag(sigmoid(d))
            %       diag(sigmoid(d))*S       D(d,p)      ],
            %
            % where
            %
            %   0 <= D_jj <= (pdata_j+p_j)/4 <= 1/2.
            %
            % Since ||S||_2=sqrt(m),
            %
            %       ||J||_2 <= sqrt(m) + 1/2.
            P.L = sqrt(m) + 0.5;

            % Self-contained handles.
            rr = m-1;

            sigmoid  = @(z) 0.5*(1+tanh(z/2));
            softplus = @(z) max(z,0) + log1p(exp(-abs(z)));

            Efun = @(x) [ ...
                S'*(-softplus(x(rr+1:rr+m))); ...
                (eLast + S*x(1:rr)).* ...
                    sigmoid(x(rr+1:rr+m)) - ...
                pdata.*sigmoid(-x(rr+1:rr+m)) ];

            Ffun = @(x) ...
                sum(pdata.*(-softplus(-x(rr+1:rr+m)))) + ...
                sum((eLast + S*x(1:rr)).* ...
                    (-softplus(x(rr+1:rr+m))));

            legacyEfun=Efun; % preserve the original small-benchmark RNG and starts
            if strcmpi(ganModel,'global')
                % Centered linear generator coupling + logistic discriminator.
                % Phi(u,d)=-(1/2)(u-u*)'S'd - sum pdata_j[sp(d_j)+sp(-d_j)].
                % J = [0,-S'/2; S/2,diag(pdata.*sech(d/2).^2/2)].
                % Symmetric part is PSD globally, ||J|| <= sqrt(m)/2 + max(pdata)/2.
                Efun = @(x) [ ...
                    -0.5*S'*x(rr+1:rr+m); ...
                    0.5*S*(x(1:rr)-ustar) + pdata.*tanh(x(rr+1:rr+m)/2) ];
                Ffun = @(x) -0.5*(x(1:rr)-ustar)'*S'*x(rr+1:rr+m) ...
                    -sum(pdata.*(softplus(x(rr+1:rr+m))+softplus(-x(rr+1:rr+m))));
                P.L = 0.5*sqrt(m)+0.5*max(pdata);
                P.model='global_logistic_surrogate';
                P.variant=sprintf('global_logistic_gan_v%d',variant);
            else
                P.globalGuaranteed=false;
                P.model='legacy_categorical_domain_only';
            end
            P.funE = Efun;
            P.funf = Ffun;
            P.resf = @(x) 0.5*sum(Efun(x).^2);
            if scaling
                P.x=P.low+rand(P.dim,1).*(P.upp-P.low);
            else
                P.x=choose_initial_point(legacyEfun,P.low,P.upp,1e-2,1.0);
            end

    end

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Mandatory analytical/numerical validation
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    if scaling
        % Pair difficulty across dimensions by targeting a common initial
        % residual. Bisection along a segment from the known root is used
        % only for benchmark generation, never by any solver.
        P.x=scale_start(P,0.1);
    end
    validate_problem(P,i,family);

    % Random tests on the actual model domain.
    for j = 1:50

        xa = P.low + rand(P.dim,1).*(P.upp-P.low);
        xb = P.low + rand(P.dim,1).*(P.upp-P.low);

        Ea = P.funE(xa);
        Eb = P.funE(xb);

        if any(~isfinite(Ea)) || any(~isfinite(Eb))
            error('Problem %d produced NaN/Inf in funE.',i);
        end

        % Numerical monotonicity test.
        mon = (Ea-Eb)'*(xa-xb);

        monTol = 1e-10*(1 + norm(Ea-Eb)*norm(xa-xb));

        if mon < -monTol
            error(['Problem %d (%s) failed monotonicity test: ', ...
                   '<dE,dx> = %e.'],i,family,mon);
        end

        % Numerical Lipschitz check.
        dx = norm(xa-xb);

        if dx > 0
            ratio = norm(Ea-Eb)/dx;

            if ratio > P.L*(1+1e-8)
                error(['Problem %d (%s) failed Lipschitz test: ', ...
                       'ratio=%e > L=%e.'],i,family,ratio,P.L);
            end
        end
    end

    % Additional off-domain spot checks (not a proof) for global models.
    if P.globalGuaranteed
        oldrng=rng;
        for jj=1:10
            xa=P.xstar+randn(P.dim,1); xb=P.xstar+randn(P.dim,1);
            de=P.funE(xa)-P.funE(xb); dx=xa-xb;
            assert(de'*dx>=-1e-10*(1+norm(de)*norm(dx)),'Global monotonicity spot check failed.');
            assert(norm(de)<=P.L*(1+1e-8)*norm(dx),'Global Lipschitz spot check failed.');
        end
        rng(oldrng);
    end
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Store
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    pname = sprintf('ME%d_%s_%s',i,family,P.variant);

    P.name = pname;

    TE.problem.(pname) = P;

    nameList{i} = sprintf('ME%d',i);
    abbrList{i} = pname;
    dimList{i}  = num2str(P.dim);

    fprintf(['Problem %3d: %-20s %-23s dim=%4d  ', ...
             'L=%9.3e  ||E(x*)||=%8.1e  PASSED\n'], ...
             i,family,P.variant,P.dim,P.L,norm(P.funE(P.xstar)));
    fprintf('             initial residual ||E(x0)|| = %.6e\n', ...
            norm(P.funE(P.x)));

end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Save TE.mat
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

TE.name     = nameList;
TE.nameAbbr = abbrList;
TE.dim      = dimList;
TE.mode=mode; TE.ganModel=ganModel; TE.seed=seed;
TE.targetSizes=sizes; TE.replicates=reps;

if ~exist(TEMEpath,'dir')
    mkdir(TEMEpath);
end

save(tefile,'TE','-v7.3');
fprintf('Saved fresh TE.mat to: %s\n',tefile);

% Reload the MAT-file and evaluate every saved handle.  This catches
% inaccessible local-function handles before running the solvers.
clear TE
Scheck = load(tefile,'TE');
TEcheck = Scheck.TE;

checkNames = fieldnames(TEcheck.problem);

for kk = 1:numel(checkNames)
    Pc = TEcheck.problem.(checkNames{kk});
    Ec = Pc.funE(Pc.x);
    fc = Pc.funf(Pc.x);

    if numel(Ec) ~= Pc.dim || any(~isfinite(Ec(:))) || ~isfinite(fc)
        error('Saved-handle reload test failed for %s.',checkNames{kk});
    end
end

TE = TEcheck;
clear TEcheck Scheck

fprintf('\n=== Benchmark generation complete ===\n');
fprintf('=== Saved-handle reload test PASSED for all problems ===\n');

end



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Choose a nontrivial feasible initial point
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function x0=scale_start(P,target)
% Stay in the feasible initialization box; target may be unattainable.
z=P.x; rz=norm(P.funE(z));
for j=1:50
    if rz>=target, break; end
    znew=P.low+rand(P.dim,1).*(P.upp-P.low);
    rnew=norm(P.funE(znew));
    if isfinite(rnew)&&rnew>rz, z=znew; rz=rnew; end
end
if rz<target
    x0=z; warning('Target initial residual not attained: %.3e',rz); return;
end
lo=0; hi=1;
for j=1:50
    mid=(lo+hi)/2;
    x0=P.xstar+mid*(z-P.xstar);
    if norm(P.funE(x0))<target, lo=mid; else, hi=mid; end
end
end

function x0 = choose_initial_point(funE,low,upp,rmin,rmax)

n = length(low);

bestx = [];
bestr = -inf;

for trial = 1:2000

    xtry = low + rand(n,1).*(upp-low);
    Etry = funE(xtry);

    if any(~isfinite(Etry(:)))
        continue;
    end

    r = norm(Etry);

    if isfinite(r) && r >= rmin && r <= rmax
        x0 = xtry;
        return;
    end

    % Keep the finite point with largest residual as fallback.
    if isfinite(r) && r > bestr
        bestr = r;
        bestx = xtry;
    end
end

% Fallback: return the best finite point found.  We do not silently return
% a near-root point.
if isempty(bestx)
    error('Unable to construct a finite initial point.');
end

x0 = bestx;

fprintf(['WARNING: desired initial residual interval [%e,%e] ', ...
         'was not attained; using residual %e.\n'],rmin,rmax,bestr);

end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Common validation
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function validate_problem(P,idx,family)

if ~(isscalar(P.L) && isfinite(P.L) && P.L > 0)
    error('Problem %d has invalid P.L.',idx);
end

if numel(P.low) ~= P.dim || numel(P.upp) ~= P.dim
    error('Problem %d has invalid bound dimensions.',idx);
end

if any(P.low >= P.upp)
    error('Problem %d has invalid bounds.',idx);
end

if numel(P.x) ~= P.dim || numel(P.xstar) ~= P.dim
    error('Problem %d has inconsistent dimensions.',idx);
end

if any(P.x < P.low) || any(P.x > P.upp)
    error('Problem %d has infeasible initial point.',idx);
end

if any(P.xstar < P.low) || any(P.xstar > P.upp)
    error('Problem %d has infeasible xstar.',idx);
end

E0 = P.funE(P.x);
Es = P.funE(P.xstar);

r0 = norm(E0);

if r0 < 1e-2
    warning('Problem %d starts too close to a root: ||E(x0)||=%e.',idx,r0);
end

if numel(E0) ~= P.dim || numel(Es) ~= P.dim
    error('Problem %d has incorrect funE dimension.',idx);
end

if any(~isfinite(E0)) || any(~isfinite(Es))
    error('Problem %d has NaN/Inf in funE.',idx);
end

if norm(Es) > 1e-9
    error('Problem %d (%s): xstar is not a root; residual=%e.', ...
          idx,family,norm(Es));
end

Phi0 = P.funf(P.x);
Phis = P.funf(P.xstar);
r0   = P.resf(P.x);

if ~isscalar(Phi0) || ~isfinite(Phi0)
    error('Problem %d has invalid funf(x0).',idx);
end

if ~isscalar(Phis) || ~isfinite(Phis)
    error('Problem %d has invalid funf(xstar).',idx);
end

if ~isscalar(r0) || ~isfinite(r0)
    error('Problem %d has invalid residual merit.',idx);
end

end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Included helper functions
%
% These are included in the source file for completeness and direct testing.
% The saved TE.funE / TE.funf handles do NOT depend on them, so TE.mat
% remains portable after loading.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% MARL objective
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function Phi = marl_value(x,Rstage,gamma,S,eLast)

r = size(S,2);

u = x(1:r);
v = x(r+1:2*r);

p = eLast + S*u;
q = eLast + S*v;

Phi = (p'*(Rstage*q))/(1-gamma);

end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% MARL monotone operator
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function E = marl_operator(x,R,S,eLast)

r = size(S,2);

u = x(1:r);
v = x(r+1:2*r);

p = eLast + S*u;
q = eLast + S*v;

Eu =  S'*(R*q);
Ev = -S'*(R'*p);

E = [Eu;Ev];

end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Robust adversarial objective
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function Phi = adversarial_value(x,A,B,eta,thetaStar)

p = length(thetaStar);
n = length(eta);

theta = x(1:p);
delta = x(p+1:p+n);

e = theta-thetaStar;

Phi = 0.5*sum((A*e).^2)/n ...
      + (e'*(B*delta))/n ...
      - 0.5*sum(eta.*delta.^2)/n;

end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Robust adversarial monotone operator
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function E = adversarial_operator(x,A,B,eta,thetaStar)

p = length(thetaStar);
n = length(eta);

theta = x(1:p);
delta = x(p+1:p+n);

e = theta-thetaStar;

Etheta = (A'*(A*e) + B*delta)/n;
Edelta = (eta.*delta - B'*e)/n;

E = [Etheta;Edelta];

end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% GAN objective
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function Phi = gan_value(x,pdata,S,eLast)

r = size(S,2);
m = length(pdata);

u = x(1:r);
d = x(r+1:r+m);

pG = eLast + S*u;

logD  = -stable_softplus(-d);
log1D = -stable_softplus(d);

Phi = sum(pdata.*logD) + sum(pG.*log1D);

end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% GAN monotone operator
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function E = gan_operator(x,pdata,S,eLast)

r = size(S,2);
m = length(pdata);

u = x(1:r);
d = x(r+1:r+m);

pG = eLast + S*u;

sigD  = stable_sigmoid(d);
sigMD = stable_sigmoid(-d);

Eu = S'*(-stable_softplus(d));
Ed = pG.*sigD - pdata.*sigMD;

E = [Eu;Ed];

end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Stable sigmoid
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function y = stable_sigmoid(z)

y = 0.5*(1+tanh(z/2));

end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Stable softplus
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function y = stable_softplus(z)

y = max(z,0) + log1p(exp(-abs(z)));

end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Residual merit
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

function f = residual_merit(E)

if any(~isfinite(E(:)))
    f = realmax;
    return;
end

r = norm(E);

if ~isfinite(r) || r > sqrt(realmax)
    f = realmax;
else
    f = 0.5*r*r;
end

end
