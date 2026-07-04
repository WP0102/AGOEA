classdef AGOEA < ALGORITHM
% <multi> <real/integer> <large/none> <multimodal> <sparse>
% Adaptive Grouping-Based Offspring Generation for Sparse Large-Scale Multimodal Multi-objective Optimization
    methods
        function main(Algorithm,Problem)
           %% Population initialization
           %% When the test problem is a real-world problem
           % Firstscore = zeros(1,Problem.D);
           % real = ~strcmp(Problem.encoding,'binary');
           % for i = 1 : 4*real
           %     if real
           %         Dec = unifrnd(repmat(Problem.lower,Problem.D,1),repmat(Problem.upper,Problem.D,1));
           %      else
           %         Dec = ones(Problem.D,Problem.D);
           %      end
           %      Mask       = eye(Problem.D);
           %      Population = Problem.Evaluation(Dec.*Mask);
           %      Firstscore = Firstscore + NDSort([Population.objs,Population.cons],inf);
           % end
           % Firstscore = Firstscore/max(Firstscore);
           % Dec  = unifrnd(repmat(Problem.lower,Problem.N,1),repmat(Problem.upper,Problem.N,1)); 
           % Mask = zeros(Problem.N,Problem.D);
           % for i = 1 : Problem.N
           %     Mask(i,TournamentSelection(2,ceil(rand*Problem.D),Firstscore)) = 1;
           % end
           
            Dec   = unifrnd(repmat(Problem.lower,Problem.N,1),repmat(Problem.upper,Problem.N,1)); 
            Mask  = zeros(Problem.N,Problem.D);
            count = ones(1,Problem.D);
            for i = 1 : Problem.N
                Mask(i,TournamentSelection(2,ceil(rand*Problem.D),count)) = 1;
                count(Mask(i,:)==1) = count(Mask(i,:)==1)+1;
            end

            Population  = Problem.Evaluation(Dec.*Mask);
           
            Glock       = false(1,Problem.D);
            K           = 1; 
            gv          = cell(1,K);
            Masks       = cell(1,K);
            Decs        = cell(1,K);
            Populations = cell(1,K);
            FrontNo     = cell(1,K);
            CrowdDis    = cell(1,K);
            CG          = cell(1,K);
            FG          = cell(1,K);
            r           = cell(1,K);
            %% Initialize the first free subpop
            for i = 1 : K
                Populations{i} = Population;
                Masks{i}       = Mask;
                Decs{i}        = Dec;
                gv{i}          = zeros(1,Problem.D);
                [Populations{i},Decs{i},Masks{i},FrontNo{i},CrowdDis{i}] = EnvironmentalSelection(Populations{i},Decs{i},Masks{i},length(Populations{i}));
                gv{i}          = Updategv(Masks{i}(FrontNo{i}==1,:),gv{i});
                CG{i}          = false(3,Problem.D);
                FG{i}          = false(3,Problem.D);
                r{i}           = ones(1,Problem.D);
            end
            Problem.N = 100;
            Tgen      = 0;
            Tdet      = 0.1*Problem.D;
            T         = 10;
            Tmax      = Problem.D*0.9;
            R         = [];
            flagF     = 0;
            free      = 1; 
           
            while Algorithm.NotTerminated(Population)
                if free 
                    %% Free Subpop Exploration Stage
                    Tgen = Tgen + 1;
                    %% Offspring generation
                    Mating = TournamentSelection(2,2*length(Populations{K}),FrontNo{K},-CrowdDis{K});
                    if flagF 
                        [OffDec,OffMask] = Operator(Problem,Decs{K}(Mating,:),Masks{K}(Mating,:),gv{K},FG{K});
                    else
                        [OffDec,OffMask] = Operator(Problem,Decs{K}(Mating,:),Masks{K}(Mating,:),gv{K},CG{K});
                    end
                    Offspring = Problem.Evaluation(OffDec.*OffMask);
                    [Populations{K},Decs{K},Masks{K},FrontNo{K},CrowdDis{K}] = EnvironmentalSelection([Populations{K},Offspring],[Decs{K};OffDec],[Masks{K};OffMask],Problem.N,Glock);
                    gv{K} = Updategv(Masks{K}(FrontNo{K}==1,:),gv{K});
                    
                    %% Periodic state monitoring
                    if Tgen >= Tdet && mod(Tgen,T) == 0 
                        [flagD,free,CG,flagF,R] = Monitoring(Problem,Population,Decs,Masks,R,CG,Tgen,Tmax);
                        %% Update coarse-grained grouping
                        if size(R,1) > 1 
                            CG{K}(3,:) = R(end,:) & R(end-1,:);
                        else
                            CG{K}(3,:) = false(1,Problem.D);
                        end   
                        Masks{K}(:,CG{K}(3,:)) = 1;
                        CG{K}(1,:) = ~Glock & ~CG{K}(3,:);

                        if flagF
                            %% Update fine-grained grouping
                            [Masks{K},FG{K},r{K}] = UpdateFG(Problem,Populations{K},Masks{K},Decs{K},double(CG{K}),r{K});
                        end

                        %% New free subpop initialization
                        if  flagD 
                            Glock = false(1,Problem.D);
                            for i = 1:K
                                Glock = Glock + CG{i}(3,:);
                            end
                            Glock  = (Glock == 1);
                            Tgen   = 0;
                            K      = K + 1;
                            r{K}   = ones(1,Problem.D);
                            gv{K}  = zeros(1,Problem.D);
                            CG{K}  = false(3,Problem.D);
                            FG{K}  = false(3,Problem.D);
                            CG{K}(1,:) = ~Glock;
                            R      = [];
                            
                            Exploration = zeros(1,Problem.D);
                            for k = 1:K-1
                                Exploration = Exploration + 1 - gv{k};
                            end
                            Tmask = zeros(Problem.N,Problem.D - sum(Glock));
                            for i = 1 : Problem.N
                                Tmask(i,TournamentSelection(2,ceil(rand*(Problem.D-sum(Glock))),Exploration(~Glock))) = 1;
                            end
                            Decs{K}  = unifrnd(repmat(Problem.lower,Problem.N,1),repmat(Problem.upper,Problem.N,1));
                            Masks{K} = zeros(Problem.N,Problem.D);
                            Masks{K}(:,~Glock) = Tmask;
                            Populations{K} = Problem.Evaluation(Decs{K}.*Masks{K});
                            [Populations{K},Decs{K},Masks{K},FrontNo{K},CrowdDis{K}] = EnvironmentalSelection(Populations{K},Decs{K},Masks{K},Problem.N,Glock); 
                        end

                        %% Switch to exploitation & discard free subpop
                        if free == 0
                            Populations{K} = [];
                            Glock = false(1,Problem.D);
                            for i = 1:K-1
                                Glock = Glock + CG{i}(3,:);
                            end
                            Glock = (Glock == 1);
                            K = K - 1;
                        end
                    end
                     Population    = [Populations{:}];
                else
                    %% Deactivated Subpop Exploitation Stage
                    gen =  19; 
                    Apop = cell(1,K);
                    Adecs = cell(1,K);
                    Amasks = cell(1,K);
                    for k = 1:K
                        Apop{k} = Populations{k};
                        Adecs{k} = Decs{k};
                        Amasks{k} = Masks{k};
                        CG{k}(1,:) = ~Glock;
                        CG{k}(2,:) = ~Glock;
                        Masks{k}(:,CG{k}(3,:)) = 1;
                    end 
                    Arc = [Apop{:}];
                    flag = 0;
                    while Algorithm.NotTerminated(Arc)
                        gen = gen + 1;
                        %% Evolve each subpopulation
                        for i = 1:K 
                           %% Update fine-grained grouping periodically
                           if mod(gen,3*T) == 0
                               flag = 1;
                               [Masks{i},FG{i},r{i}] = UpdateFG(Problem,Populations{i},Masks{i},Decs{i},double(CG{i}),r{i});
                               CG{i}(3,:) = FG{i}(3,:);
                           end

                           %% Offspring generation
                           Mating  = TournamentSelection(2,2*length(Populations{i}),FrontNo{i},-CrowdDis{i});
                           if mod(gen,3*T)  <= T && flag
                               [OffDec,OffMask] = Operator(Problem,Decs{i}(Mating,:),Masks{i}(Mating,:),gv{i},FG{i});
                           else
                               flag = 0;
                               [OffDec,OffMask] = Operator(Problem,Decs{i}(Mating,:),Masks{i}(Mating,:),gv{i},CG{i});
                           end
                           Offspring = Problem.Evaluation(OffDec.*OffMask);
                           [Populations{i},Decs{i},Masks{i},FrontNo{i},CrowdDis{i}] = EnvironmentalSelection([Populations{i},Offspring],[Decs{i};OffDec],[Masks{i};OffMask],Problem.N);
                           gv{i} = Updategv(Masks{i}(FrontNo{i}==1,:),gv{i});
                           Apop{i}  = [Apop{i},Populations{i}(FrontNo{i}==1)];
                           Adecs{i} = [Adecs{i};Decs{i}(FrontNo{i}==1,:)];
                           Amasks{i}= [Amasks{i};Masks{i}(FrontNo{i}==1,:)];
                           if length(Apop{i}) > Problem.N
                              [Apop{i},Adecs{i},Amasks{i},~,~] = EnvironmentalSelection(Apop{i},Adecs{i},Amasks{i},Problem.N);
                           end
                        end
                        
                        %% Update coarse-grained grouping
                        if mod(gen,T) == 0
                            for k = 1:K
                                CG{k}(3,:) = mean(Masks{k},1) >= 0.5;
                                Glock = Glock + CG{k}(3,:);
                                if mod(gen,50) == 0
                                    [Populations{i},Decs{i},Masks{i},FrontNo{i},CrowdDis{i}] = EnvironmentalSelection([Populations{i},Apop{i}],[Decs{i};Adecs{i}],[Masks{i};Amasks{i}],Problem.N,~CG{i}(1,:)&Glock);
                                end
                            end
                            Glock = (Glock == 1);
                            for k = 1:K
                                CG{k}(1,:) = ~Glock;
                                CG{k}(2,:) = ~Glock;
                                Masks{k}(:,CG{k}(3,:)) = 1;
                            end 
                        end
                        Arc = [Apop{:}];
                    end
                 end
             end
         end
    end
end