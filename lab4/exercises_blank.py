# Exercises in order to perform laboratory work


# Import of modules
import numpy as np
from matplotlib.pyplot import hist, plot, show, grid, title, xlabel, ylabel, legend, axis, imshow


def tar_imp_hists(all_scores, all_labels):
    # Function to compute target and impostor histogram
    
    tar_scores = []
    imp_scores = []

    ###########################################################
    # Here is your code
    for score, lable in  zip(all_scores, all_labels):
        if lable == 1:
            tar_scores.append(score)
        else:
            imp_scores.append(score)
    
    ###########################################################
    
    tar_scores = np.array(tar_scores)
    imp_scores = np.array(imp_scores)
    
    return tar_scores, imp_scores

def llr(all_scores, all_labels, tar_scores, imp_scores, gauss_pdf):
    # Function to compute log-likelihood ratio
    
    tar_scores_mean = np.mean(tar_scores)
    tar_scores_std  = np.std(tar_scores)
    imp_scores_mean = np.mean(imp_scores)
    imp_scores_std  = np.std(imp_scores)
    
    all_scores_sort   = np.zeros(len(all_scores))
    ground_truth_sort = np.zeros(len(all_scores), dtype='bool')
    
    ###########################################################
    # Here is your code
    idx_sort = np.argsort(all_scores)

    all_scores_sort = np.array(all_scores)[idx_sort]
    ground_truth_sort = np.array(all_labels)[idx_sort].astype(bool)
    
    ###########################################################
    
    tar_gauss_pdf = np.zeros(len(all_scores))
    imp_gauss_pdf = np.zeros(len(all_scores))
    LLR           = np.zeros(len(all_scores))
    
    ###########################################################
    # Here is your code
    tar_gauss_pdf = gauss_pdf(
        all_scores_sort,
        tar_scores_mean,
        tar_scores_std)

    imp_gauss_pdf = gauss_pdf(
        all_scores_sort,
        imp_scores_mean,
        imp_scores_std)

    LLR = np.log(tar_gauss_pdf / imp_gauss_pdf)
    
    ###########################################################
    
    return ground_truth_sort, all_scores_sort, tar_gauss_pdf, imp_gauss_pdf, LLR

def map_test(ground_truth_sort, LLR, tar_scores, imp_scores, P_Htar):
    # Function to perform maximum a posteriori test
    
    len_thr = len(LLR)
    fnr_thr = np.zeros(len_thr)
    fpr_thr = np.zeros(len_thr)
    P_err   = np.zeros(len_thr)
    
    for idx in range(len_thr):
        solution = LLR > LLR[idx]                                      # decision
        
        err = (solution != ground_truth_sort)                          # error vector
        
        fnr_thr[idx] = np.sum(err[ ground_truth_sort])/len(tar_scores) # prob. of Type I  error P(Dimp|Htar), false negative rate (FNR)
        fpr_thr[idx] = np.sum(err[~ground_truth_sort])/len(imp_scores) # prob. of Type II error P(Dtar|Himp), false positive rate (FPR)
        
        P_err[idx]   = fnr_thr[idx]*P_Htar + fpr_thr[idx]*(1 - P_Htar) # prob. of error
    
    # Plot error's prob.
    plot(LLR, P_err, color='blue')
    xlabel('$LLR$'); ylabel('$P_e$'); title('Probability of error'); grid(); show()
        
    P_err_idx = np.argmin(P_err) # argmin of error's prob.
    P_err_min = fnr_thr[P_err_idx]*P_Htar + fpr_thr[P_err_idx]*(1 - P_Htar)
    
    return LLR[P_err_idx], fnr_thr[P_err_idx], fpr_thr[P_err_idx], P_err_min

def neyman_pearson_test(ground_truth_sort, LLR, tar_scores, imp_scores, fnr):
    # Function to perform Neyman-Pearson test
    
    thr   = 0.0
    fpr   = 0.0
    
    ###########################################################
    # Here is your code
    fnr_thr = np.zeros(len(LLR))
    fpr_thr = np.zeros(len(LLR))
    
    for idx in range(len(LLR)):
        solution = LLR > LLR[idx]
        err = solution != ground_truth_sort
        
        fnr_thr[idx] = np.sum(
            err[ground_truth_sort]
        ) / len(tar_scores)
        
        fpr_thr[idx] = np.sum(
            err[~ground_truth_sort]
        ) / len(imp_scores)
    
    idx = np.argmin(np.abs(fnr_thr - fnr))
    
    thr = LLR[idx]
    fpr = fpr_thr[idx]
    
    ###########################################################
    
    return thr, fpr

def bayes_test(ground_truth_sort, LLR, tar_scores, imp_scores, P_Htar, C00, C10, C01, C11):
    # Function to perform Bayes' test
    
    thr   = 0.0
    fnr   = 0.0
    fpr   = 0.0
    AC    = 0.0
    
    ###########################################################
    # Here is your code
    len_thr = len(LLR)

    fnr_thr = np.zeros(len_thr)
    fpr_thr = np.zeros(len_thr)
    AC_thr  = np.zeros(len_thr)

    for idx in range(len_thr):

        # решение: target, если LLR выше порога
        solution = LLR > LLR[idx]

        # где решение не совпало с ground truth
        err = (solution != ground_truth_sort)

        # false negative rate
        fnr_thr[idx] = (
            np.sum(err[ground_truth_sort]) / len(tar_scores)
        )

        # false positive rate
        fpr_thr[idx] = (
            np.sum(err[~ground_truth_sort]) / len(imp_scores)
        )

        # true positive rate
        tpr = 1 - fnr_thr[idx]

        # true negative rate
        tnr = 1 - fpr_thr[idx]

        # Bayes average cost
        AC_thr[idx] = (
            C00 * tpr * P_Htar
            + C10 * fnr_thr[idx] * P_Htar
            + C01 * fpr_thr[idx] * (1 - P_Htar)
            + C11 * tnr * (1 - P_Htar)
        )

    # индекс минимальной средней стоимости
    AC_idx = np.argmin(AC_thr)

    # соответствующий порог
    thr = LLR[AC_idx]

    # ошибки для этого порога
    fnr = fnr_thr[AC_idx]
    fpr = fpr_thr[AC_idx]

    # минимальная средняя стоимость
    AC = AC_thr[AC_idx]

    
    
    ###########################################################
    
    return thr, fnr, fpr, AC

def minmax_test(ground_truth_sort, LLR, tar_scores, imp_scores, P_Htar_thr, C00, C10, C01, C11):
    # Function to perform minimax test
    
    thr    = 0.0
    fnr    = 0.0
    fpr    = 0.0
    AC     = 0.0
    P_Htar = 0.0
    
    ###########################################################
    # Here is your code
    AC_P  = np.zeros(len(P_Htar_thr))
    thr_P = np.zeros(len(P_Htar_thr))
    fnr_P = np.zeros(len(P_Htar_thr))
    fpr_P = np.zeros(len(P_Htar_thr))
    
    for p_idx, P in enumerate(P_Htar_thr):
        
        AC_thr  = np.zeros(len(LLR))
        fnr_thr = np.zeros(len(LLR))
        fpr_thr = np.zeros(len(LLR))
        
        for idx in range(len(LLR)):
            
            solution = LLR > LLR[idx]
            err = solution != ground_truth_sort
            
            fnr_thr[idx] = np.sum(
                err[ground_truth_sort]
            ) / len(tar_scores)
            
            fpr_thr[idx] = np.sum(
                err[~ground_truth_sort]
            ) / len(imp_scores)
            
            tpr = 1 - fnr_thr[idx]
            tnr = 1 - fpr_thr[idx]
            
            AC_thr[idx] = (
                C00 * tpr * P
                + C10 * fnr_thr[idx] * P
                + C01 * fpr_thr[idx] * (1 - P)
                + C11 * tnr * (1 - P)
            )
        
        idx_min = np.argmin(AC_thr)
        
        AC_P[p_idx]  = AC_thr[idx_min]
        thr_P[p_idx] = LLR[idx_min]
        fnr_P[p_idx] = fnr_thr[idx_min]
        fpr_P[p_idx] = fpr_thr[idx_min]
    
    idx_max = np.argmax(AC_P)
    
    P_Htar = P_Htar_thr[idx_max]
    thr = thr_P[idx_max]
    fnr = fnr_P[idx_max]
    fpr = fpr_P[idx_max]
    AC = AC_P[idx_max]
    
    
    ###########################################################
    
    return thr, fnr, fpr, AC, P_Htar