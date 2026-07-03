function [Mask,FG,count] = UpdateFG(Problem,Father,OffMask,OffDec,CG,count)
% The update of fine-grained grouping in AGOEA
    d_core   = CG(3,:);
    [~, D]   = size(OffMask);
    Mask     = OffMask;

    %% Divide individuals
    Fit = pdist2(d_core,OffMask,'hamming');
    fit = Fit';
    idxcut = kmeans(Fit',2);
    if mean(fit(idxcut==1))<= mean(fit(idxcut==2))
        P_high = find(idxcut'== 1) ; 
        P_low  = find(idxcut'== 2); 
    else
        P_high = find(idxcut'== 2) ; 
        P_low  = find(idxcut'== 1) ; 
    end

    dim = logical(d_core);
    r_core = count(dim);
    %% For P_high
    maskforhigh = Mask(P_high,dim);
    for i = 1 : length(P_high)
        for0 = find(maskforhigh(i,:));
        if ~isempty(for0)
            maskforhigh(i,for0(TournamentSelection(2,1,r_core(for0)))) = 0;
        end
        r_core(maskforhigh(i,for0) == 0) = r_core(maskforhigh(i,for0) == 0) +1 ;
    end
    count(dim) = r_core;
    OffMask(P_high,dim) = maskforhigh;
    
    dim = ~d_core;
    %% For P_low
    r_core = ones(1,sum(dim));
    maskforlow = Mask(P_low,dim);
    for i =  1 : length(P_low)
        for0 = find(maskforlow(i,:));
        if ~isempty(for0)
            maskforlow(i,for0(TournamentSelection(2,1,r_core(for0)))) = 0;
        end
        r_core(maskforlow(i,for0) == 0) = r_core(maskforlow(i,for0) == 0) + 1;
    end
    OffMask(P_low,dim) = maskforlow;

    Offspring = Problem.Evaluation(OffDec.*OffMask);
    dimScore = zeros(1,D);

    %% Calculate dimScore
    for i = 1 : length(P_high)
        dominance = compareTwoSolutions(Father(P_high(i)).objs,Offspring(P_high(i)).objs);
        m = find((Mask(P_high(i),:)&~OffMask(P_high(i),:)));
        switch dominance
            case 1
                dimScore(m) = dimScore(m) + 1;
            case -1
                dimScore(m) = dimScore(m) - 1;
            case 0
                dimScore(m) = dimScore(m) + 0.5;
        end
    end
    for i = 1 : length(P_low)
        dominance = compareTwoSolutions(Father(P_low(i)).objs,Offspring(P_low(i)).objs);
        m = find((Mask(P_low(i),:)&~OffMask(P_low(i),:)));
        switch dominance
            case 1
                dimScore(m) = dimScore(m) + 1;
            case -1
                dimScore(m) = dimScore(m) - 1;
            case 0
                dimScore(m) = dimScore(m) + 0.5;
        end
    end

    Mask(:,d_core&(dimScore < 0)) = 0;
    %% FG construction
    FG(3,:) = d_core & (dimScore >= 0); 
    FG(2,:) = ~FG(3,:) & (dimScore > 0);
    FG(1,:) = ~(FG(3,:) | FG(2,:)) & (FG(1,:) & (dimScore >= 0));
end

function [dominance] = compareTwoSolutions(solA, solB)
    a_dominates_b = true; 
    b_dominates_a = true;  
    for i = 1:length(solA)
        if solA(i) > solB(i) 
            a_dominates_b = false;
        end
        if solB(i) > solA(i)  
            b_dominates_a = false;
        end
    end
        
    if a_dominates_b && ~b_dominates_a
        dominance = 1;  
    elseif b_dominates_a && ~a_dominates_b
        dominance = -1; 
    else
        dominance = 0;  
    end
    
end
