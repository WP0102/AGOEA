function gv = Updategv(Mask,gv)
% The update of guiding vector in AGOEA
    Impactor  = sum(Mask,2);
    Impactor  = Impactor/max(Impactor);
    score   = repmat(Impactor,1,size(Mask,2));
    scorematrix     = score.*Mask;
    gv = 0.5*gv + 0.5*(1-mean(scorematrix,1));
end

