function [flagD,free,CG,flagF,R] = Monitoring(Problem,Populations,Decs,Masks,R,CG,Tgen,Tmax)
% The monitoring module of AGOEA
    K     = length(Populations)/Problem.N; 
    flagD = 0;
    flagF = 0;
    free  = 1;
    front = ones(1,K);
    
    %% Record dimension activation state
    R = [R;mean(Masks{K},1)>=0.5];
    l = size(R, 1);
    if K == 1 
        if Tgen >= Tmax
            flagD = 1;
            return;
        end
        if l >= 5
            lastrows = R(end - 4:end, :);
            flagD = all(all(lastrows(1, :) == lastrows(2:end, :), 2)) & Tgen >= Tmax/2;
            if ~flagD 
                lastrows = R(end - 2:end, :);
                flagF = all(all(lastrows(end,:) == lastrows, 2));
            end
        end
        return;
    else
        %% Convergence evaluation
        [ranks,~] = NDSort(Populations.objs,Populations.cons,length(Populations));
        freeF = mean(ranks(Problem.N*(K-1)+1:length(Populations)));
        baseF = mean(ranks(1:Problem.N));
        if freeF <= baseF
            flagD = 1;
            return;
        end

        %% Check stable dimension state
        test = 0;
        if Tgen < Tmax && Tgen > Tmax/2
            if l >= 5
                lastrows = R(end - 4:end, :);
                test = all(all(lastrows(1, :) == lastrows(2:end, :), 2));
            end
        end
        
        %% Subpop similarity detection
        if Tgen >= Tmax || test
            for m = 1:K-1
                front(m) = mean(ranks(Problem.N*(m-1)+1:Problem.N*m));
            end
            front = front/sum(front);
            f = front(1:K-1);
            [~,Rank] = sort(f,'descend');

            N = size(Masks{K},1);
            flagD = 1;

            for a = 1:K-1  
                i = Rank(a);
                %% Construct test population
                test_mask = false(N/2, Problem.D);   
                for j = 1:N/2
                    test_mask(j,CG{K}(3,:)) = 1;
                    test_mask(j,CG{i}(3,:)) = 1;
                end
                test_dec = zeros(N/2,Problem.D);
                test_mask(:,1) = 1;
                test_dec(:,CG{K}(3,:)) = Decs{K}(1:N/2,CG{K}(3,:));
                test_dec(:,CG{i}(3,:)) = Decs{i}(1:N/2,CG{i}(3,:));
                interDim = CG{K}(3,:) & CG{i}(3,:);
                test_dec(:,interDim) = test_dec(:,interDim)/2;
                test_pop = Problem.Evaluation(test_dec.*test_mask);
                %% Non-dominated sorting
                pop_f = Populations(Problem.N*(K-1)+1:Problem.N*(K-1)+50);
                pop_i = Populations(Problem.N*(i-1)+1:Problem.N*(i-1)+50);
                [~, Front] = ESelection([pop_i,pop_f,test_pop], 1.5*N);
                Sim = sum(Front(N+1:1.5*N)==1) >= (sum(Front(0.5*N+1:N)==1)+sum(Front(1:0.5*N)==1))/2;
                if Sim
                    flagD = 0;
                    free = 0;
                    return;
                end 
            end
            return;
        end
    end
    
    if  l >= 3
        lastrows = R(end - 2:end, :);
        flagF = all(all(lastrows(1,:) == lastrows, 2));
    end
end

function [Population,FrontNo] = ESelection(Population,N)
    PopObj = Population.objs;
    
    %% Non-dominated sorting
    [FrontNo,MaxFNo] = NDSort(PopObj,Population.cons,N);
    Next = FrontNo < MaxFNo;
    
    %% Crowding distance
    CrowdDis = CrowdingDistance(PopObj,FrontNo);
    
    %% Last front selection
    Last = find(FrontNo==MaxFNo);
    [~,Rank] = sort(CrowdDis(Last),'descend');

    remain = min(N - sum(Next), length(Rank));
    if remain > 0
        Next(Last(Rank(1:remain))) = true;
    end
    
    %% New population 
    Population = Population(Next);
    FrontNo    = FrontNo(Next);

end