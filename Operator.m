function [OffDec,OffMask] = Operator(Problem,ParentDec,ParentMask,gv,G)
% The operator of AGOEA
    d_exp  = G(1,:);
    d_pro  = G(2,:);
    d_core = G(3,:);

    %% Parameter setting
    [N,D]       = size(ParentDec);
    Parent1Mask = ParentMask(1:N/2,:);
    Parent2Mask = ParentMask(N/2+1:end,:);
    Parent1Mask(:,d_core) = 1;
    Parent2Mask(:,d_core) = 1;
    OffMask = Parent1Mask;
    dim_temp = true(1,Problem.D);
    if sum(d_pro) == sum(d_exp)
        c = 1;
        dim_temp = d_pro;
    elseif sum(d_pro) > 0
        c = 0.5;
    else
        c = 1;
    end
    %% Crossover operation
    for i = 1 : N/2
        if rand < 0.5
            index = find(d_exp&Parent1Mask(i,:)&~Parent2Mask(i,:));
            index = index(TS(-gv(index)));
            OffMask(i,index) = 0;
        else
            index = find(d_exp&~Parent1Mask(i,:)&Parent2Mask(i,:));
            index = index(TS(gv(index)));
            OffMask(i,index) = 1;
        end
    end
   
    %% Mutation operation
    d_pro = find(d_pro);
    for i = 1 : ceil(c*N/2)
        if rand < 0.5
            index = find(dim_temp&OffMask(i,:));
            index = index(TS(-gv(index)));
            OffMask(i,index) = 0;
        else
            index = find(dim_temp&~OffMask(i,:));
            index = index(TS(gv(index)));
            OffMask(i,index) = 1;
        end   
    end 

    count = ones(1,D);
    %% Directed mutation
    for i = ceil(c*N/2)+1: N/2
        index = d_pro(~OffMask(i,d_pro));
        index = index(TS(count(index)));
        OffMask(i,index) = 1;
        count(index) = count(index) + 1;
    end
    OffMask(:,d_core) = 1;

    Parent1Dec  = ParentDec(1:floor(end/2),:);
    Parent2Dec  = ParentDec(floor(end/2)+1:floor(end/2)*2,:);
    
     %% Crossover and mutation for dec
     if any(Problem.encoding~=4)
         [OffDec,~,~] = GOperatorGAhalf(Problem,Parent1Dec,Parent2Dec,4);	
         OffDec(:,Problem.encoding==4) = 1;
     else
         OffDec = ones(size(Parent1Dec));
     end   
end

function index = TS(Fitness)
    if isempty(Fitness)
        index = [];
    else
        index = TournamentSelection(2,1,Fitness);
    end
end

function [Offspring,outIndexList,chosengroups] = GOperatorGAhalf(Problem,Parent1,Parent2,numberOfGroups)

    [proC,disC,~,disM] = deal(1,20,1,20);
    [N,D] = size(Parent1);
    
    %% Genetic operators for real encoding
    beta = zeros(N,D);
    mu   = rand(N,D);
    beta(mu<=0.5) = (2*mu(mu<=0.5)).^(1/(disC+1));
    beta(mu>0.5)  = (2-2*mu(mu>0.5)).^(-1/(disC+1));
    beta = beta.*(-1).^randi([0,1],N,D);
    beta(rand(N,D)<0.5) = 1;
    beta(repmat(rand(N,1)>proC,1,D)) = 1;
    Offspring = (Parent1+Parent2)/2+beta.*(Parent1-Parent2)/2;
    
    [outIndexList,~] = CreateGroups(numberOfGroups,Offspring,D); 
    chosengroups = randi(numberOfGroups,size(outIndexList,1),1);
    Site = outIndexList == chosengroups;
    mu   = rand(N,1);
    mu   = repmat(mu,1,D);
    temp = Site & mu<=0.5;

    Lower = repmat(Problem.lower(1:size(Offspring, 2)),size(Offspring, 1),1);
    Upper = repmat(Problem.upper(1:size(Offspring, 2)),size(Offspring, 1),1);
    Offspring       = min(max(Offspring,Lower),Upper);
    Offspring(temp) = Offspring(temp)+(Upper(temp)-Lower(temp)).*((2.*mu(temp)+(1-2.*mu(temp)).*...
                      (1-(Offspring(temp)-Lower(temp))./(Upper(temp)-Lower(temp))).^(disM+1)).^(1/(disM+1))-1);
    temp = Site & mu>0.5;
    Offspring(temp) = Offspring(temp)+(Upper(temp)-Lower(temp)).*(1-(2.*(1-mu(temp))+2.*(mu(temp)-0.5).*...
                      (1-(Upper(temp)-Offspring(temp))./(Upper(temp)-Lower(temp))).^(disM+1)).^(1/(disM+1)));    
end


function [outIndexArray,numberOfGroupsArray] = CreateGroups(numberOfGroups, xPrime, numberOfVariables)
    outIndexArray = [];
    numberOfGroupsArray = [];
    noOfSolutions = size(xPrime,1);
    for sol = 1:noOfSolutions        
        varsPerGroup = floor(numberOfVariables/numberOfGroups);
        vars = xPrime(sol,:);
        [~,I] = sort(vars);
        outIndexList = ones(1,numberOfVariables);
        for i = 1:numberOfGroups-1
            outIndexList(I(((i-1)*varsPerGroup)+1:i*varsPerGroup)) = i;
        end
        outIndexList(I(((numberOfGroups-1)*varsPerGroup)+1:end)) = numberOfGroups;    
        outIndexArray = [outIndexArray;outIndexList];
        numberOfGroupsArray = [numberOfGroupsArray;numberOfGroups];    
    end
end