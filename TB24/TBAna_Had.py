#############################################
### Analysis script for 2024 Test Beam  #####
### of the dual-readout prototype DRAGO #####
### A. Pareti, 12 Feb 2025              #####
### andrea.pareti01@ateneo.pv.it        #####
#############################################

import pandas as pd
import numpy as np
import ROOT 
import uproot
from scipy import optimize
from collections import namedtuple
import math
from array import array


# do not show plots when running through ssh
ROOT.gROOT.SetBatch(True)

calibfolder = "/home/apareti/hidra/TB24/ElectronEnergyScan/"

infolder = "/home/apareti/hidra/TB24/PionEnergyScan/"
pedfolder = "/home/apareti/hidra/TB24/PedestalRuns/"

treename = "Ftree"
chi_value = 0.35




# Mean Z barycenter for electromagnetic showers at 40 GeV
meanZbarS_ele = 227.718  # in mm
meanZbarC_ele = 228.643

att_length_S = 3700. 
att_length_C = 3900.

Tcoord = namedtuple("Tower", ["x", "y"])
TowerCoordinates_S = {"TS60": Tcoord(x = -128., y=-169.8), "TS61": Tcoord(x = 0., y=-169.8), "TS62": Tcoord(x = 128., y=-169.8), 
                    "TS50": Tcoord(x = -128., y=-141.5), "TS51": Tcoord(x = 0., y=-141.5), "TS52": Tcoord(x = 128., y=-141.5),
                    "TS40": Tcoord(x = -128., y=-113.2), "TS41": Tcoord(x = 0., y=-113.2), "TS42": Tcoord(x = 128., y=-113.2),
                    "TS30": Tcoord(x = -128., y=-84.9), "TS31": Tcoord(x = 0., y=-84.9), "TS32": Tcoord(x = 128., y=-84.9),
                    "TS20": Tcoord(x = -128., y=-56.6), "TS21": Tcoord(x = 0., y=-56.6), "TS22": Tcoord(x = 128., y=-56.6),
                    "TS10": Tcoord(x = -128., y=-28.3), "TS11": Tcoord(x = 0., y=-28.3), "TS12": Tcoord(x = 128., y=-28.3),
                    "TS17": Tcoord(x = -128., y=0.), "TS00": Tcoord(x = 0., y=0.), "TS13": Tcoord(x = 128., y=0.),
                    "TS16": Tcoord(x = -128., y=28.3), "TS15": Tcoord(x = 0., y=28.3), "TS14": Tcoord(x = 128., y=28.3),
                    "TS25": Tcoord(x = -128., y=56.6), "TS24": Tcoord(x = 0., y=56.6), "TS23": Tcoord(x = 128., y=56.6),
                    "TS35": Tcoord(x = -128., y=84.9), "TS34": Tcoord(x = 0., y=84.9), "TS33": Tcoord(x = 128., y=84.9),
                    "TS45": Tcoord(x = -128., y=113.2), "TS44": Tcoord(x = 0., y=113.2), "TS43": Tcoord(x = 128., y=113.2),
                    "TS55": Tcoord(x = -128., y=141.5), "TS54": Tcoord(x = 0., y=141.5), "TS53": Tcoord(x = 128., y=141.5)
}
TowerCoordinates_C = {"TC60": Tcoord(x = -128., y=-169.8), "TC61": Tcoord(x = 0., y=-169.8), "TC62": Tcoord(x = 128., y=-169.8), 
                    "TC50": Tcoord(x = -128., y=-141.5), "TC51": Tcoord(x = 0., y=-141.5), "TC52": Tcoord(x = 128., y=-141.5),
                    "TC40": Tcoord(x = -128., y=-113.2), "TC41": Tcoord(x = 0., y=-113.2), "TC42": Tcoord(x = 128., y=-113.2),
                    "TC30": Tcoord(x = -128., y=-84.9), "TC31": Tcoord(x = 0., y=-84.9), "TC32": Tcoord(x = 128., y=-84.9),
                    "TC20": Tcoord(x = -128., y=-56.6), "TC21": Tcoord(x = 0., y=-56.6), "TC22": Tcoord(x = 128., y=-56.6),
                    "TC10": Tcoord(x = -128., y=-28.3), "TC11": Tcoord(x = 0., y=-28.3), "TC12": Tcoord(x = 128., y=-28.3),
                    "TC17": Tcoord(x = -128., y=0.), "TC00": Tcoord(x = 0., y=0.), "TC13": Tcoord(x = 128., y=0.),
                    "TC16": Tcoord(x = -128., y=28.3), "TC15": Tcoord(x = 0., y=28.3), "TC14": Tcoord(x = 128., y=28.3),
                    "TC25": Tcoord(x = -128., y=56.6), "TC24": Tcoord(x = 0., y=56.6), "TC23": Tcoord(x = 128., y=56.6),
                    "TC35": Tcoord(x = -128., y=84.9), "TC34": Tcoord(x = 0., y=84.9), "TC33": Tcoord(x = 128., y=84.9),
                    "TC45": Tcoord(x = -128., y=113.2), "TC44": Tcoord(x = 0., y=113.2), "TC43": Tcoord(x = 128., y=113.2),
                    "TC55": Tcoord(x = -128., y=141.5), "TC54": Tcoord(x = 0., y=141.5), "TC53": Tcoord(x = 128., y=141.5)
}

# Compute x barycenter
def compute_bary_x_sci(row):
    numerator = sum(TowerCoordinates_S[t].x * row[t] for t in TowerCoordinates_S)
    denominator = sum(row[t] for t in TowerCoordinates_S)
    return numerator / denominator if denominator != 0 else np.nan
def compute_bary_x_cer(row):
    numerator = sum(TowerCoordinates_C[t].x * row[t] for t in TowerCoordinates_C)
    denominator = sum(row[t] for t in TowerCoordinates_C)
    return numerator / denominator if denominator != 0 else np.nan
def compute_bary_y_sci(row):
    numerator = sum(TowerCoordinates_S[t].y * row[t] for t in TowerCoordinates_S)
    denominator = sum(row[t] for t in TowerCoordinates_S)
    return numerator / denominator if denominator != 0 else np.nan
def compute_bary_y_cer(row):
    numerator = sum(TowerCoordinates_C[t].y * row[t] for t in TowerCoordinates_C)
    denominator = sum(row[t] for t in TowerCoordinates_C)
    return numerator / denominator if denominator != 0 else np.nan

def GetBarycenterXY(df):
    df['bary_x_sci'] = df.apply(compute_bary_x_sci, axis=1)
    df['bary_y_sci'] = df.apply(compute_bary_y_sci, axis=1)
    df['bary_x_cer'] = df.apply(compute_bary_x_cer, axis=1)
    df['bary_y_cer'] = df.apply(compute_bary_y_cer, axis=1)


def compute_attenuation_correction(z, lambda_att):
    return math.exp( (2500.-z)/lambda_att )

def GetAttenuationCorrection(df):
    df["AttenuationCorrection_sci"] = np.exp( -(df["z_residual_y_sci"]-180)/3670. )
    df["AttenuationCorrection_cer"] = np.exp( -(df["z_residual_y_sci"]-180)/3800. )

    df["energyS_attenuation"] = df["totPMTSene"]*df["AttenuationCorrection_sci"]
    df["energyC_attenuation"] = df["totPMTCene"]*df["AttenuationCorrection_cer"]



def GetPMTnoise():
    print("\n... Calculating PMT noise")

    PedestalRuns = ["0771", "0777", "0780", "0781", "0784", "0796"]

    PmtNoiseHistS = ROOT.TH1D("PmtNoiseHistS", "PmtNoiseHistS", 100, -5., 5.)
    PmtNoiseHistC = ROOT.TH1D("PmtNoiseHistC", "PmtNoiseHistC", 100, -5., 5.)

    for index, run in enumerate(PedestalRuns):
        filename = "physics_sps2024_run" + run + ".root"

        root_file = uproot.open(pedfolder+filename)
        tree = root_file[treename]
        data = tree.arrays(library="pd")    

        #print(filename, data)
        for pmtS, pmtC in zip(data["totPMTSene"], data["totPMTCene"]):
            PmtNoiseHistS.Fill(pmtS)
            PmtNoiseHistC.Fill(pmtC)

    cNoise = ROOT.TCanvas("cNoise", "cNoise", 1400, 1200)
    PmtNoiseHistS.SetLineColor(ROOT.kRed); PmtNoiseHistS.SetLineWidth(2);  PmtNoiseHistS.Draw()      
    PmtNoiseHistC.SetLineColor(ROOT.kBlue); PmtNoiseHistC.SetLineWidth(2);  PmtNoiseHistC.Draw("same")

    PmtNoiseHistS.Fit("gaus"); PmtNoiseHistC.Fit("gaus")
    RmsNoiseS = PmtNoiseHistS.GetFunction("gaus").GetParameter(2)
    RmsNoiseC = PmtNoiseHistC.GetFunction("gaus").GetParameter(2)
    #print("rms S: ", RmsNoiseS, "\trms C: ", RmsNoiseC)

    cNoise.Draw()
    cNoise.SaveAs("Noise.png")
    return(RmsNoiseS, RmsNoiseC)




def GetDF(run, Cut, filename, energy, containment): 
    print("Using file: ", filename, energy)
    root_file = uproot.open(infolder+filename)
    tree = root_file[treename]
    data = tree.arrays(cut=Cut, library="pd")

    # define Asymmetry variable 
    data["AsymS"] = (data["TS24"] - data["TS21"]) / (data["TS24"] + data["TS21"] )
    data["AsymC"] = (data["TC24"] - data["TC21"]) / (data["TC24"] + data["TC21"] )

    # define partial barycenter variable 
    data["BaryS"] = (data["TS00"]-28.3*data["TS11"]+28.3*data["TS15"])/(data["TS00"]+data["TS11"]+data["TS15"])
    data["BaryC"] = (data["TC00"]-28.3*data["TC11"]+28.3*data["TC15"])/(data["TC00"]+data["TC11"]+data["TC15"])

    data["pmtS_cont"] = data["totPMTSene"]/containment
    data["pmtC_cont"] = data["totPMTCene"]/containment

    data["totDRene"] = (data["totPMTSene"]-chi_value*data["totPMTCene"]) / (1-chi_value)
    data["totDRene_cont"] = data["totDRene"]/containment

    # input truth energy to dataframe
    data["TruthE"] = energy
    return data



def DrawColzPlot(outfile, ctitle, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, nbinY, ymin, ymax):
    cCanva = ROOT.TCanvas(ctitle, "{0};{1};{2}".format(labelPlot, labelX, labelY), 1400, 1200)
    colHist = ROOT.TH2D(ctitle, "{0};{1};{2}".format(labelPlot, labelX, labelY), nbinX, xmin, xmax, nbinY, ymin, ymax)
    for xval, yval in zip(varX, varY):
        colHist.Fill(xval, yval)
    colHist.Draw("colz")
    cCanva.SaveAs(outfile)


def DrawProfPlot(outfile, ctitle, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, ymin, ymax, markerStyle=20, markerColor=ROOT.kBlue):
    cCanva = ROOT.TCanvas(ctitle, "{0};{1};{2}".format(labelPlot, labelX, labelY), 1400, 1200)
    myProf = ROOT.TProfile(ctitle, "{0};{1};{2}".format(labelPlot, labelX, labelY), nbinX, xmin, xmax)
    for xval, yval in zip(varX, varY):
        myProf.Fill(xval, yval)
    myProf.SetMarkerStyle(markerStyle); myProf.SetMarkerColor(markerColor)
    myProf.SetMinimum(ymin); myProf.SetMaximum(ymax)
    myProf.Draw("prof")
    cCanva.SaveAs(outfile)


def Draw2ProfPlot(energy, outfile, ctitle, varX, varY1, varY2, labelPlot1, labelPlot2, labelX, labelY, nbinX, xmin, xmax, ymin, ymax, leg, legtex1, legtex2, markerStyle1=20, markerStyle2=22, markerColor1=ROOT.kRed, markerColor2=ROOT.kBlue):
    cCanva = ROOT.TCanvas(ctitle, "{0};{1};{2}".format(labelPlot1, labelX, labelY), 600, 600)
    cCanva.SetLeftMargin(0.15); cCanva.SetRightMargin(0.05)
    myProf1 = ROOT.TProfile(ctitle, "{0};{1};{2}".format(labelPlot1, labelX, labelY), nbinX, xmin, xmax)
    ctitle2 = ctitle+"2"
    myProf2 = ROOT.TProfile(ctitle2, "{0};{1};{2}".format(labelPlot2, labelX, labelY), nbinX, xmin, xmax)

    for xval, yval1, yval2 in zip(varX, varY1, varY2):
        myProf1.Fill(xval, yval1)
        myProf2.Fill(xval, yval2)
    
    #myProf1.SetMinimum(ymin); myProf2.SetMinimum(ymin)
    #myProf1.SetMaximum(ymax); myProf2.SetMaximum(ymax)
    #ROOT.gPad.Modified(); ROOT.gPad.Update()
    ROOT.gPad.SetTicks(1,1)
    myMin = min(energy-6*np.sqrt(energy), energy*0.5)
    myMax = energy+3*np.sqrt(energy)

    #myMax = 1.2*max(myProf1.GetMaximum(), myProf2.GetMaximum());
    myProf1.SetMaximum(myMax); myProf2.SetMaximum(myMax)
    #myMin = 0.8*min(myProf1.GetMinimum(), myProf2.GetMinimum());
    myProf1.SetMinimum(myMin); myProf2.SetMinimum(myMin)

    #myMax = 1.5*max(myProf1.GetMaximum(), myProf2.GetMaximum()); myProf1.SetMaximum(165.); myProf2.SetMaximum(165.)

    myProf1.SetMarkerStyle(markerStyle1); myProf1.SetMarkerColor(markerColor1); myProf1.SetLineColor(markerColor1); myProf1.SetLineWidth(2); myProf1.SetMarkerSize(1.2) 
    myProf2.SetMarkerStyle(markerStyle2); myProf2.SetMarkerColor(markerColor2); myProf2.SetLineColor(markerColor2); myProf2.SetLineWidth(2); myProf2.SetMarkerSize(1.2)
    
    myProf1.Draw("")
    myProf2.Draw("same")

    leg.AddEntry(myProf1, legtex1, "EP")
    leg.AddEntry(myProf2, legtex2, "EP")
    leg.SetBorderSize(0)
    leg.SetTextSize(0.035)
    leg.Draw()
    cCanva.SaveAs(outfile)
    ROOT.gPad.SetTicks(1,0)






# Return profile of timing information, considering most probable values instead of truth energy
def GetTDCProfilesMPV(data, energy, mpv_sci, mpv_cer, mpv_dr, min_tdc_calib_sci, max_tdc_calib_sci, min_tdc_calib_cer, max_tdc_calib_cer):

    # profile energy over TS11 or TC11 TDC information
    DReneStdcProf = ROOT.TProfile("DReneStdcprof_{0}GeV".format(energy), r" DR Energy profile over TDC_TS11 {0}GeV; TDC_TS11 (ns); E_DR/E".format(energy), 20, min_tdc_calib_sci, max_tdc_calib_sci)
    DReneCtdcProf = ROOT.TProfile("DReneCtdcprof_{0}GeV".format(energy), r" DR Energy profile over TDC_TC11 {0}GeV; TDC_TC11 (ns); E_DR/E".format(energy), 20, min_tdc_calib_cer, max_tdc_calib_cer)
    ScieneStdcProf = ROOT.TProfile("ScieneStdcprof_{0}GeV".format(energy), r"S Energy profile over TDC_TS11 {0}GeV; TDC_TS11 (ns); E_S/E".format(energy), 20, min_tdc_calib_sci, max_tdc_calib_sci)
    CereneCtdcProf = ROOT.TProfile("CereneStdcprof_{0}GeV".format(energy), r"C Energy profile over TDC_TC11 {0}GeV; TDC_TC11 (ns); E_C/E".format(energy), 20, min_tdc_calib_cer, max_tdc_calib_cer)

    # Fill profiles
    for DRene, asymS,  asymC, tdcS, tdcC in zip(data["totDRene_cont"].values, data["AsymS"].values, data["AsymC"].values, data["TDC_TS11"].values, data["TDC_TC11"].values):
        DReneStdcProf.Fill(tdcS, DRene/mpv_dr)
        DReneCtdcProf.Fill(tdcC, DRene/mpv_dr)

    for pmtS, pmtC, asymS, asymC, tdcS, tdcC  in zip(data["pmtS_cont"], data["pmtC_cont"], data["AsymS"], data["AsymC"], data["TDC_TS11"].values, data["TDC_TC11"].values):
        ScieneStdcProf.Fill(tdcS, pmtS/mpv_sci)
        CereneCtdcProf.Fill(tdcC, pmtC/mpv_cer)

    # Fit TDC with a straight line
    f1 = DReneStdcProf.Fit("pol1", "SQ", "", min_tdc_calib_sci, max_tdc_calib_sci)
    f2 = DReneCtdcProf.Fit("pol1", "SQ", "", min_tdc_calib_cer, max_tdc_calib_cer)
    f3 = ScieneStdcProf.Fit("pol1", "SQ", "", min_tdc_calib_sci, max_tdc_calib_sci)
    f4 = CereneCtdcProf.Fit("pol1", "SQ", "", min_tdc_calib_cer, max_tdc_calib_cer)
    # Get fitted function
    fDReneStdc = DReneStdcProf.GetFunction("pol1")
    fDReneCtdc = DReneCtdcProf.GetFunction("pol1")
    fScieneStdc = ScieneStdcProf.GetFunction("pol1")
    fCereneCtdc = CereneCtdcProf.GetFunction("pol1")

    # Get fitted function
    fDReneStdc.SetRange(0.7*min_tdc_calib_sci, 1.5*max_tdc_calib_sci)
    fDReneCtdc.SetRange(0.7*min_tdc_calib_cer, 1.5*max_tdc_calib_cer)
    fScieneStdc.SetRange(0.7*min_tdc_calib_sci, 1.5*max_tdc_calib_sci)
    fCereneCtdc.SetRange(0.7*min_tdc_calib_cer, 1.5*max_tdc_calib_cer)

    # return profile and fitted function
    return DReneStdcProf, DReneCtdcProf, ScieneStdcProf, CereneCtdcProf, fDReneStdc, fDReneCtdc, fScieneStdc, fCereneCtdc


# Same as before, considering Barycentre of three towers that provide timing
def GetTimeBarycenterProfiles(data, energy, mpv_sci, mpv_cer, min_tdc_calib_sci, max_tdc_calib_sci, min_tdc_calib_cer, max_tdc_calib_cer):

    # profile energy over TS11 or TC11 TDC information
    ScieneBaryTimeSciProf = ROOT.TProfile("ScieneBaryTimeProf_{0}GeV".format(energy), r"S Energy profile over time barycenter (S) {0}GeV; Time (ns); E_S/E".format(energy), 20, min_tdc_calib_sci, max_tdc_calib_sci)
    CereneBaryTimeCerProf = ROOT.TProfile("CereneBaryTimeprof_{0}GeV".format(energy), r"C Energy profile over time barycenter {0}GeV; Time (ns); E_C/E".format(energy), 20, min_tdc_calib_cer, max_tdc_calib_cer)

    for pmtS, pmtC, timeS, timeC  in zip(data["pmtS_cont"], data["pmtC_cont"], data["BaryTimeS"].values, data["BaryTimeC"].values):
        ScieneBaryTimeSciProf.Fill(timeS, pmtS/mpv_sci)
        CereneBaryTimeCerProf.Fill(timeC, pmtC/mpv_cer)

    # Fit TDC with a straight line
    f3 = ScieneBaryTimeSciProf.Fit("pol1", "SQ", "", min_tdc_calib_sci, max_tdc_calib_sci)
    f4 = CereneBaryTimeCerProf.Fit("pol1", "SQ", "", min_tdc_calib_cer, max_tdc_calib_cer)
    # Get fitted function
    fScieneBaryTime = ScieneBaryTimeSciProf.GetFunction("pol1")
    fCereneBaryTime = CereneBaryTimeCerProf.GetFunction("pol1")

    # Get fitted function
    fScieneBaryTime.SetRange(0.5*min_tdc_calib_sci, 2*max_tdc_calib_sci)
    fCereneBaryTime.SetRange(0.5*min_tdc_calib_cer, 2*max_tdc_calib_cer)

    # return profile and fitted function
    return ScieneBaryTimeSciProf, CereneBaryTimeCerProf, fScieneBaryTime, fCereneBaryTime





def GetProfileFit(data, energy, funcname, varx, vary, nbinsX, xmin, xmax, profname, labelX, labelY, fitmin, fitmax):
    prof = ROOT.TProfile("{0}_{1}".format(profname, energy), "{0}_{1};{2};{3}".format(profname, energy, labelX, labelY), nbinsX, xmin, xmax)
    for x, y in zip(data[varx], data[vary]):
        prof.Fill(x, y/energy)
    prof.Fit(funcname, "Q", "", fitmin, fitmax)
    fit = prof.GetFunction(funcname)
    cTestProfile = ROOT.TCanvas("cProfile_{0}".format(profname), "{0}_{1}".format(profname, energy), 1400, 1200)
    prof.SetMarkerStyle(20); prof.SetMarkerColor(ROOT.kBlack); prof.SetMarkerSize(2); fit.SetLineColor(ROOT.kRed)
    prof.Draw()
    fit.Draw("same")
    cTestProfile.SaveAs("profile_{0}_{1}.png".format(profname, energy))
    return prof, fit




def DrawEnergyHist(dfs, energies, binning_S, binning_C, varname_S, varname_C):
    #ROOT.gStyle.SetOptStat(0)
    histlistS = []; histlistC = []; histlistDR = []; histlistDRcorr = []
    for i, (df, energy) in enumerate(zip(dfs, energies)):
        histS = ROOT.TH1D("histS{0}".format(energy), "histS{0}; E [GeV]; Normalized Counts".format(energy), 160, 0., 160)
        histC = ROOT.TH1D("histC{0}".format(energy), "histC{0}; E [GeV]; Normalized Counts".format(energy), 160, 0., 160)
        histDR = ROOT.TH1D("histDR{0}".format(energy), "histDR{0}; E [GeV]; Normalized Counts".format(energy), 160, 0., 160)
        histDRcorr = ROOT.TH1D("histDRcorr{0}".format(energy), "histDRcorr{0}; E [GeV]; Normalized Counts".format(energy), 160, 0., 160)


        for varS, varC, varDR, varDRcorr in zip(df[varname_S], df[varname_C], df["totDRene"], df["totDRene_cont"]): 
            histS.Fill(varS)
            histC.Fill(varC)
            histDR.Fill(varDR)
            histDRcorr.Fill(varDRcorr)

        histS.SetLineColor(i+1)
        histC.SetLineColor(i+1)
        histDR.SetLineColor(i+1)
        histDRcorr.SetLineColor(i+1)

        histlistS.append(histS)
        histlistC.append(histC)
        histlistDR.append(histDR)
        histlistDRcorr.append(histDRcorr)        

    c_histS = ROOT.TCanvas("c_histS", "c_histS", 1400, 1200)
    c_histS.SetRightMargin(0.05)
    c_histS.SetLeftMargin(0.15)
    leg = ROOT.TLegend(0.67, 0.60, 0.92, 0.88)
    leg.SetTextSize(0.018)
    for hist, energy in zip(histlistS, energies):
        hist.SetTitle(varname_S)
        integral = hist.Integral()
        scale_factor = 1/integral
        hist.SetLineWidth(2)
        hist.Scale(scale_factor)
        hist.Draw("same hist")
        leg.AddEntry(hist,"{0}, {1} GeV".format(varname_S, energy))
        leg.Draw()
    c_histS.SaveAs("HistCollection_S_{0}.png".format(varname_S))

    c_histC = ROOT.TCanvas("c_histC", "c_histC", 1400, 1200)
    c_histC.SetRightMargin(0.05)
    c_histC.SetLeftMargin(0.15)
    leg = ROOT.TLegend(0.67, 0.60, 0.92, 0.88)
    leg.SetTextSize(0.018)   
    for hist, energy in zip(histlistC, energies):
        hist.SetTitle(varname_C)
        integral = hist.Integral()
        scale_factor = 1/integral
        hist.Scale(scale_factor)
        hist.SetLineWidth(2)
        hist.Draw("same hist")
        leg.AddEntry(hist, "{0}, {1} GeV".format(varname_C, energy))
        leg.Draw()
    c_histC.SaveAs("HistCollection_C_{0}.png".format(varname_C))
    
    c_histDR = ROOT.TCanvas("c_histDR", "c_histDR", 1400, 1200)
    c_histDR.SetRightMargin(0.05)
    c_histDR.SetLeftMargin(0.15)
    leg = ROOT.TLegend(0.67, 0.60, 0.92, 0.88)
    leg.SetTextSize(0.018)   
    for hist, energy in zip(histlistDR, energies):
        hist.SetTitle("Dual-Readout ene")
        integral = hist.Integral()
        scale_factor = 1/integral
        hist.Scale(scale_factor)
        hist.SetLineWidth(2)
        hist.Draw("same hist")
        leg.AddEntry(hist, "{0}, {1} GeV".format("Dual-Readout ene", energy))
        leg.Draw()
    c_histDR.SaveAs("HistCollection_DR_{0}.png".format("DRene"))
    
    c_histDRcorr = ROOT.TCanvas("c_histDRcorr", "c_histDRcorr", 1400, 1200)
    c_histDRcorr.SetRightMargin(0.05)
    c_histDRcorr.SetLeftMargin(0.15)
    leg = ROOT.TLegend(0.67, 0.60, 0.92, 0.88)
    leg.SetTextSize(0.018)   
    for hist, energy in zip(histlistDRcorr, energies):
        hist.SetTitle("DR ene, corrected for containment")
        integral = hist.Integral()
        scale_factor = 1/integral
        hist.Scale(scale_factor)
        hist.SetLineWidth(2)
        hist.Draw("same hist")
        leg.AddEntry(hist, "{0}, {1} GeV".format("DR ene, corrected for containment", energy))
        leg.Draw()
    c_histDRcorr.SaveAs("HistCollection_DRcorr_{0}.png".format("DReneCorr"))
    

def DrawFem(energy, eneS, eneC, labelS, labelC, title, outname):
    ROOT.gStyle.SetOptStat(0)
    cFem = ROOT.TCanvas(title, title, 600, 600)
    cFem.SetLeftMargin(0.13); cFem.SetRightMargin(0.14)
    histfem = ROOT.TH2D("histfem{0}GeV".format(energy), "{3}, {0}GeV;{1}/E;{2}/E".format(energy, labelS, labelC, title), 50, 0., 1.5, 50, 0., 1.5)
    for s, c in zip(eneS, eneC):
        histfem.Fill(s/energy, c/energy)
    histfem.Draw("colz")

    femPoint = ROOT.TGraph(1, array('d',[1.0]), array('d',[1.0]))
    femPoint.SetMarkerStyle(29); femPoint.SetMarkerSize(4); femPoint.SetMarkerColor(ROOT.kOrange+7)
    femPoint.Draw("P same")


    alignLeft = 0.20
    alignTop = 0.80   
    tex0 = ROOT.TLatex(alignLeft, alignTop, "TB24 DRAGO")
    tex0.SetNDC()
    tex0.SetTextFont(72)
    tex0.SetTextSize(0.042)
    tex0.SetLineWidth(2)
    tex0.Draw("same")	
 
    tex1 = ROOT.TLatex(alignLeft+0.25,alignTop,"Preliminary")
    #tex1 = ROOT.TLatex(alignLeft+0.25,alignTop,"Preliminary (Timing correction)")
    #tex1 = ROOT.TLatex(alignLeft+0.25,alignTop,"Preliminary (Asymmetry correction)")
    tex1.SetNDC()
    tex1.SetTextFont(42)
    tex1.SetTextSize(0.042)
    tex1.SetLineWidth(2)
    tex1.Draw("same")	

    cFem.SaveAs("{0}{1}.pdf".format(outname, energy))
    #ROOT.gStyle.SetOptStat(1)











##################################################################################
############################### Main #############################################

def main():

    # Pion energy scan runs
    runs = ["1000", "0967", "0966", "0965", "0963", "0962"]
    #runs = ["1019", "0967", "0966", "0965", "0963", "0962"]


    energies = [20, 40, 60, 80, 100, 120]

    # Expected containment given by simulation
    exp_containment = [0.874604, 0.883744, 0.888958, 0.893272, 0.895216, 0.89727]


    # Final one
    myCut = "(abs(XDWC2 - XDWC1) < 5) & (abs(YDWC2 - YDWC1)<5) & (totPMTSene>0) & (PShower<450) & (TailC<400) & (TailC>170) & (totLeakage<6500) & (MCounter<160) & (PShower>350) & (YDWC2>-20) & (YDWC2<5) & (XDWC2>-20) & (XDWC2<20)"
    
    # test
    #myCut = "(abs(XDWC2 - XDWC1) < 5) & (abs(YDWC2 - YDWC1)<5) & (totPMTSene>0) & (PShower<450) & (TailC<400) & (TailC>170) & (totLeakage<6500) & (MCounter<160) & (PShower>350) & (YDWC2>-20) & (YDWC2<5) & (XDWC2>-20) & (XDWC2<20) & (totLeakage>4500)"
    #myCut = "(TDC_TS00>600)"
    #myCut = "(abs(XDWC2 - XDWC1) < 5) & (abs(YDWC2 - YDWC1)<5) & (totPMTSene>0) & (PShower<450) & (TailC<400) & (TailC>170) & (totLeakage<5500) & (MCounter<160) & (PShower>350) & (YDWC2>-20) & (YDWC2<5) & (XDWC2>-20) & (XDWC2<20)"
    #myCut = "(abs(XDWC2 - XDWC1) < 5) & (abs(YDWC2 - YDWC1)<5) & (totPMTSene>0) & (PShower<450) & (TailC<400) & (TailC>170) & (totLeakage<6500) & (MCounter<160) & (PShower>350) & (YDWC2>-20) & (YDWC2<5) & (XDWC2>-20) & (XDWC2<20) & (L02+L03+L04)<1100"



    varProf = "YDWC2"
    cut_x_min = [-19.83, -16.74, -16.22, -15.95, -15.60, -16.12, -16.07, -15.50]
    cut_x_max = [23.90, 22.19, 23.27, 23.44, 24.27, 23.79, 23.63, 24.12]
    cut_y_min = [-26.54, -25.80, -26.15, -26.15, -26.39, -25.63, -25.63, -26.03]
    cut_y_max = [13.38, 10.89, 9.72, 9.50, 9.86, 10.89, 10.54, 10.17]


    # TDC profiles
    DReneTdcFitSvec = []; DReneProfSvec = []
    DReneTdcFitCvec = []; DReneProfCvec = [] 
    SciTdcFitvec = []; SciTdcProfvec = []
    CerTdcFitvec = []; CerTdcProfvec = [] 


    # Store ntuples as pandas dataframes
    dfs = []

    # array of dataframe with corrected energies
    dfCorrected_array = []
    ROOT.gStyle.SetOptStat(111111)

    # Arrays to store reco energy parameters
    MeanVec_S=[]; RmsVec_S=[]; MeanErrVec_S=[]; RmsErrVec_S=[] 
    MeanVec_C=[]; RmsVec_C=[]; MeanErrVec_C=[]; RmsErrVec_C=[] 
    MeanVec_Comb=[]; RmsVec_Comb=[]; MeanErrVec_Comb=[]; RmsErrVec_Comb=[] 

    sciene_mean = []; sciene_rms = []; cerene_mean = []; cerene_rms = []; drene_mean = []; drene_rms = []
    z_mean = []; z_mean_err = []

    # First loop: prepare data and extract parametrizations for asymmetry and TDC information    
    for index, (run, energy, cont) in enumerate(zip(runs, energies, exp_containment)):
        print("\n#######################\nSTARTING RUN {}\n#########################\n".format(run))
        filename = "physics_sps2024_run" + run + ".root"
        #print(filename, energy, cont)
        print("file: ", filename, "\tEnergy: ", energy, "\tExpected containment: ", cont)
        #ROOT.gStyle.SetOptFit(0)
        print("Current cuts on DWCs: ", cut_x_min[index], cut_x_max[index], cut_y_min[index], cut_y_max[index])
        #CurrentCut = myCut + " & (XDWC2 > {0}) & (XDWC2 < {1}) & (YDWC2 > {2}) & (YDWC2 < {3})".format(cut_x_min[index], cut_x_max[index], cut_y_min[index], cut_y_max[index]) 
        CurrentCut = myCut

        df = GetDF(run, CurrentCut, filename, energy, cont)

        df_nocut = GetDF(run, "(totPMTSene > 0) & (totPMTCene > 0)", filename, energy, cont)


 

        # raw energy histograms, after cuts, corrected from average containment
        scienehist = ROOT.TH1D("h_sci_ene{0}".format(energy), "totPMTSene after cuts, containment correction applied ({0} GeV); E [GeV]; Counts".format(energy), 100, 0., energy+1.2*energy)
        cerenehist = ROOT.TH1D("h_cer_ene{0}".format(energy), "totPMTCene after cuts, containment correction applied ({0} GeV); E [GeV]; Counts".format(energy), 100, 0., energy+1.2*energy)
        drenehist = ROOT.TH1D("h_dr_ene{0}".format(energy), "DR Energy, containment correction applied ({0} GeV); E [GeV]; Counts".format(energy), 100, 0., energy+1.2*energy)

        # raw energy histograms, before cuts, corrected from average containment
        h_totPMTSene_raw = ROOT.TH1D("h_totPMTSene_raw{0}".format(energy), "Total S energy ({0} GeV); E [GeV]; Counts".format(energy), 100, 0., energy+1.2*energy)
        h_totPMTCene_raw = ROOT.TH1D("h_totPMTCene_raw{0}".format(energy), "Total C energy ({0} GeV); E [GeV]; Counts".format(energy), 100, 0., energy+1.2*energy)
        h_totPMTSene_cut = ROOT.TH1D("h_totPMTSene_cut{0}".format(energy), "Total S energy ({0} GeV); E [GeV]; Counts".format(energy), 100, 0., energy+1.2*energy)
        h_totPMTCene_cut = ROOT.TH1D("h_totPMTCene_cut{0}".format(energy), "Total C energy ({0} GeV); E [GeV]; Counts".format(energy), 100, 0., energy+1.2*energy)
        h_totPMTDRene = ROOT.TH1D("h_DRene{0}".format(energy), "Total DR energy ({0} GeV); E [GeV]; Counts".format(energy), 100, 0., energy+1.4*energy)

        for pmtS, pmtC in zip(df_nocut["totPMTSene"], df_nocut["totPMTCene"]):
            h_totPMTSene_raw.Fill(pmtS)
            h_totPMTCene_raw.Fill(pmtC)
        for pmtS, pmtC in zip(df["totPMTSene"], df["totPMTCene"]):
            h_totPMTSene_cut.Fill(pmtS)
            h_totPMTCene_cut.Fill(pmtC)
        for ene in df["totDRene"]:
            h_totPMTDRene.Fill(ene)   


        
        ROOT.gStyle.SetOptStat(0)
        c = ROOT.TCanvas("c", "c", 600, 600)
        c.SetLeftMargin(0.15); c.SetRightMargin(0.05)
        h_totPMTSene_cut.SetLineColor(ROOT.kRed+1); h_totPMTSene_cut.SetLineWidth(2); h_totPMTSene_cut.SetFillColorAlpha(ROOT.kRed, 0.2)
        h_totPMTSene_raw.SetLineColor(ROOT.kBlack); h_totPMTSene_raw.SetLineWidth(2); h_totPMTSene_raw.SetFillColorAlpha(ROOT.kGray, 0.4)
        h_totPMTSene_raw.SetMaximum(h_totPMTSene_raw.GetMaximum()*1.2)
        h_totPMTSene_raw.Draw()
        h_totPMTSene_cut.Draw("same") 
        leg = ROOT.TLegend(0.63, 0.73, 0.88, 0.88); leg.SetBorderSize(0); leg.SetTextSize(0.035); leg.AddEntry(h_totPMTSene_raw, "Before cuts", "f"); leg.AddEntry(h_totPMTSene_cut, "After cuts", "f"); leg.SetFillColor(0); leg.Draw()       
        c.SaveAs("totPMTSene_{0}GeV.pdf".format(energy))
        del c
        c = ROOT.TCanvas("c", "c", 600, 600)
        c.SetLeftMargin(0.15); c.SetRightMargin(0.05)
        h_totPMTCene_cut.SetLineColor(ROOT.kBlue); h_totPMTCene_cut.SetLineWidth(2); h_totPMTCene_cut.SetFillColorAlpha(ROOT.kBlue, 0.2)
        h_totPMTCene_raw.SetLineColor(ROOT.kBlack); h_totPMTCene_raw.SetLineWidth(2); h_totPMTCene_raw.SetFillColorAlpha(ROOT.kGray, 0.4)
        h_totPMTCene_raw.SetMaximum(h_totPMTCene_raw.GetMaximum()*1.2)
        h_totPMTCene_raw.Draw()
        h_totPMTCene_cut.Draw("same")
        leg = ROOT.TLegend(0.63, 0.73, 0.88, 0.88); leg.SetBorderSize(0); leg.SetTextSize(0.035); leg.AddEntry(h_totPMTCene_raw, "Before cuts", "f"); leg.AddEntry(h_totPMTCene_cut, "After cuts", "f");  leg.SetFillColor(0); leg.Draw()       
        c.SaveAs("totPMTCene_{0}GeV.pdf".format(energy))
        del c
        c = ROOT.TCanvas("c", "c", 600, 600)
        c.SetLeftMargin(0.15); c.SetRightMargin(0.05)
        h_totPMTDRene.SetLineColor(ROOT.kGreen+1); h_totPMTDRene.SetLineWidth(2); h_totPMTDRene.SetFillColorAlpha(ROOT.kGreen, 0.2)
        h_totPMTDRene.Draw("same")
        leg = ROOT.TLegend(0.63, 0.73, 0.88, 0.88); leg.SetBorderSize(0); leg.SetTextSize(0.035); leg.AddEntry(h_totPMTDRene, "DR, #chi={0}".format(chi_value), "f"); leg.SetFillColor(0); leg.Draw()       
        c.SaveAs("DRene_AfterCuts_{0}GeV.pdf".format(energy))
        del c
 


        
        df["C+S/E (PMT)"] = (df["totPMTSene"]+df["totPMTCene"])/energy

        for eneS, eneC, eneDR in zip(df["pmtS_cont"], df["pmtC_cont"], df["totDRene_cont"]):
            scienehist.Fill(eneS)
            cerenehist.Fill(eneC)
            drenehist.Fill(eneDR)

        # Plot energy distributinons  for S/C/DR
        
        ROOT.gStyle.SetOptStat(1111)
        ROOT.gStyle.SetStatFontSize(0.033)  
        ROOT.gStyle.SetStatW(0.25)         
        ROOT.gStyle.SetStatH(0.25)         

        cS = ROOT.TCanvas("cS{0}".format(energy), "cS{0}".format(energy), 600, 600)
        cS.SetLeftMargin(0.14); cS.SetRightMargin(0.12)
        scienehist.SetLineColor(ROOT.kRed); scienehist.SetLineWidth(2)
        scienehist.Draw()
        cS.SaveAs("scieneTest{0}.png".format(energy))    

        cC = ROOT.TCanvas("cC{0}".format(energy), "cC{0}".format(energy), 600, 600)
        cC.SetLeftMargin(0.14); cC.SetRightMargin(0.12)
        cerenehist.SetLineColor(ROOT.kBlue); cerenehist.SetLineWidth(2)
        cerenehist.Draw()
        cC.SaveAs("cereneTest{0}.png".format(energy))    
        cDR = ROOT.TCanvas("cDR{0}".format(energy), "cDR{0}".format(energy), 600, 600)
        cDR.SetLeftMargin(0.14); cDR.SetRightMargin(0.12)
        drenehist.SetLineColor(ROOT.kGreen+2); drenehist.SetLineWidth(2); drenehist.SetFillColorAlpha(ROOT.kGreen+1, 0.1)
        drenehist.Draw()
        cDR.SaveAs("dreneTest{0}.pdf".format(energy))   
        


        #############################################
        # Append raw histograms for energy response plotting
        #sciene_mean.append(h_totPMTSene_cut.GetMean()); 
        #sciene_rms.append(h_totPMTSene_cut.GetMeanError())    
        #cerene_mean.append(h_totPMTCene_cut.GetMean()); 
        #cerene_rms.append(h_totPMTCene_cut.GetMeanError())    
        #drene_mean.append(drenehist.GetMean());           # DR, with containment correction
        #drene_rms.append(drenehist.GetMeanError())

        sciene_mean.append(scienehist.GetMean()); 
        sciene_rms.append(scienehist.GetMeanError())    
        cerene_mean.append(cerenehist.GetMean()); 
        cerene_rms.append(cerenehist.GetMeanError())    
        drene_mean.append(drenehist.GetMean());           # DR, with containment correction
        drene_rms.append(drenehist.GetMeanError())

        #drene_mean.append(h_totPMTDRene.GetMean());            # DR, no containment correction 
        #drene_rms.append(h_totPMTDRene.GetMeanError())



        # Get the bin with the highest content (most probable bin)
        mp_bin_sci = scienehist.GetMaximumBin()
        mpv_sci = scienehist.GetXaxis().GetBinCenter(mp_bin_sci)
        mp_bin_cer = cerenehist.GetMaximumBin()
        mpv_cer = cerenehist.GetXaxis().GetBinCenter(mp_bin_cer)
        mp_bin_dr = drenehist.GetMaximumBin()
        mpv_dr = drenehist.GetXaxis().GetBinCenter(mp_bin_dr)


        print(f"Sciene MPV: {mpv_sci:.2f}")
        print(f"Cerene MPV: {mpv_cer:.2f}")
        print(f"DRene MPV: {mpv_dr:.2f}")



        # cleanup for TDCs
        min_tdc_sci = 600.; max_tdc_sci = 800.
        min_tdc_cer = 600.; max_tdc_cer = 800.

        if(run=="1019"): 
            min_tdc_sci = 800.; max_tdc_sci = 1150.
            min_tdc_cer = 800.; max_tdc_cer = 1150.

        if(run=="1000"): 
            df["TDC_TS11"] = df["TDC_TS11"]-60; df["TDC_TC11"] = df["TDC_TC11"]-60
            df["TDC_TS15"] = df["TDC_TS15"]-60; df["TDC_TC15"] = df["TDC_TC15"]-60
            df["TDC_TS00"] = df["TDC_TS00"]-60; df["TDC_TC00"] = df["TDC_TC00"]-60



        df = df[df["TDC_TS00"]>min_tdc_sci]
        df = df[df["TDC_TS11"]>min_tdc_sci]
        df = df[df["TDC_TS15"]>min_tdc_sci]
        df = df[df["TDC_TC11"]>min_tdc_cer]
        df = df[df["TDC_TC15"]>min_tdc_cer]
        df = df[df["TDC_TC00"]>min_tdc_cer]
        df = df[df["TDC_TC11"]<max_tdc_cer]
        df = df[df["TDC_TS11"]<max_tdc_sci]        
        

        time_resol = 140.
        if(run=="1019"):
            time_resol = 100


        # change tdc value to time in [ns]
        df["TDC_TS00"] = df["TDC_TS00"]*time_resol/1000; df["TDC_TS11"] = df["TDC_TS11"]*time_resol/1000; df["TDC_TS15"] = df["TDC_TS15"]*time_resol/1000; 
        df["TDC_TC00"] = df["TDC_TC00"]*time_resol/1000; df["TDC_TC11"] = df["TDC_TC11"]*time_resol/1000; df["TDC_TC15"] = df["TDC_TC15"]*time_resol/1000; 



        # Plot DR energy versus total leakage
        ROOT.gStyle.SetOptStat(0)
        h2_drene_leakage = ROOT.TH2D("h2_drene_leakage{0}".format(energy), "Energy Vs Total leakage ({0} GeV); Total Leakage [ADC];E [GeV]".format(energy), 50, 4200., 6600., 50, energy-6*np.sqrt(energy), energy+5*np.sqrt(energy))
        for drene, leak in zip(df["totDRene_cont"], df["totLeakage"]):
            h2_drene_leakage.Fill(leak, drene)

        c = ROOT.TCanvas("c", "c", 600, 600)
        c.SetLeftMargin(0.12); c.SetRightMargin(0.13)
        h2_drene_leakage.Draw("COLZ")    
        c.SaveAs("EnergyVsLeakage{0}GeV.pdf".format(energy))
        del c

        #min_tdc_sci = 600; max_tdc_sci = 720
        #min_tdc_cer = 600; max_tdc_cer = 675

        min_tdc_calib_sci = df['TDC_TS11'].mean() - 7*df['TDC_TS11'].std()
        min_tdc_calib_cer = df['TDC_TC11'].mean() - 7*df['TDC_TC11'].std()
        max_tdc_calib_sci = df['TDC_TS11'].mean() + 7*df['TDC_TS11'].std()
        max_tdc_calib_cer = df['TDC_TC11'].mean() + 7*df['TDC_TC11'].std()



        df = df[df["TDC_TS00"]>min_tdc_calib_sci]
        df = df[df["TDC_TS11"]>min_tdc_calib_sci]
        df = df[df["TDC_TS15"]>min_tdc_calib_sci]
        df = df[df["TDC_TC11"]>min_tdc_calib_cer]
        df = df[df["TDC_TC15"]>min_tdc_calib_cer]
        df = df[df["TDC_TC00"]>min_tdc_calib_cer]
        df = df[df["TDC_TC11"]<max_tdc_calib_cer]
        df = df[df["TDC_TS11"]<max_tdc_calib_sci]

        #################################################
        ######### Construct barycenter variable #########

        # Define Time barycenter 
        df["BaryTimeS"] = (  (df["TS00"]*df["TDC_TS00"] + df["TS11"]*df["TDC_TS11"] + df["TS15"]*df["TDC_TS15"])/(df["TS00"]+df["TS11"]+df["TS15"])  )
        df["BaryTimeC"] = (  (df["TC00"]*df["TDC_TC00"] + df["TC11"]*df["TDC_TC11"] + df["TC15"]*df["TDC_TC15"])/(df["TC00"]+df["TC11"]+df["TC15"])  )
        BaryTimeSciHist = ROOT.TH1D("BaryTimeSciHist_{0}GeV".format(energy), "Barycenter time (S) ({0}GeV); Time [ns]; Counts".format(energy), 30, min_tdc_calib_sci, max_tdc_calib_sci)
        BaryTimeCerHist = ROOT.TH1D("BaryTimeCerHist_{0}GeV".format(energy), "Barycenter time (C) ({0}GeV); Time [ns]; Counts".format(energy), 30, min_tdc_calib_sci, max_tdc_calib_sci)
        for timeS, timeC in zip(df["BaryTimeS"].values, df["BaryTimeC"].values):
            BaryTimeSciHist.Fill(timeS)
            BaryTimeCerHist.Fill(timeC)


        # Construct (X, Y) barycenter and residual variables
        GetBarycenterXY(df)

        # Align Y modules with muon data
        df["bary_y_sci"] = df["bary_y_sci"] - 6. -18.
        df["bary_y_cer"] = df["bary_y_cer"] - 6. -18.


        df["residual_x_sci"] = df["XDWC2"] - df["bary_x_sci"]
        df["residual_y_sci"] = df["YDWC2"] - df["bary_y_sci"]
        df["residual_x_cer"] = df["XDWC2"] - df["bary_x_cer"]
        df["residual_y_cer"] = df["YDWC2"] - df["bary_y_cer"]

        residualX_sci_hist = ROOT.TH1D("ResidualX_sci_{0}GeV".format(energy), "Residual X (S channel) "+str(energy)+"GeV;X_{DWC} - X_{bary}[mm]; Counts", 200, -100,100)
        residualY_sci_hist = ROOT.TH1D("ResidualY_sci_{0}GeV".format(energy), "Residual Y (S channel) "+str(energy)+"GeV;Y_{DWC} - Y_{bary}[mm]; Counts", 200, -100,100)
        residualX_cer_hist = ROOT.TH1D("ResidualX_cer_{0}GeV".format(energy), "Residual X (C channel) "+str(energy)+"GeV;X_{DWC} - X_{bary}[mm]; Counts", 200, -100,100)
        residualY_cer_hist = ROOT.TH1D("ResidualY_cer_{0}GeV".format(energy), "Residual Y (C channel) "+str(energy)+"GeV;Y_{DWC} - Y_{bary}[mm]; Counts", 200, -100,100)

        for xS, yS, xC, yC in zip(df["residual_x_sci"], df["residual_y_sci"], df["residual_x_cer"], df["residual_y_cer"]):
            residualX_sci_hist.Fill(xS)
            residualY_sci_hist.Fill(yS)
            residualX_cer_hist.Fill(xC)
            residualY_cer_hist.Fill(yC)


        cResidualX = ROOT.TCanvas("cResidualX{0}GeV".format(energy), "cResidualX{0}".format(energy), 1400, 1200)
        residualX_sci_hist.Draw()
        cResidualX.SaveAs("ResidualX{0}GeV.png".format(energy))
        cResidualY = ROOT.TCanvas("cResidualY{0}GeV".format(energy), "cResidualY{0}".format(energy), 1400, 1200)
        residualY_sci_hist.Draw()
        cResidualY.SaveAs("ResidualY{0}GeV.png".format(energy))


        ang_horz = 2.5
        ang_horz = ang_horz*2*math.pi/360
        ang_vert = 2.5
        ang_vert = ang_vert*2*math.pi/360

        print("\nHorizontal angle: ", ang_horz)
        df["z_residual_y_sci"] = df["residual_y_sci"]/math.tan(ang_vert)
        df["z_residual_x_sci"] = -df["residual_x_sci"]/math.tan(ang_horz)
        df["z_residual_y_cer"] = df["residual_y_cer"]/math.tan(ang_vert)
        df["z_residual_x_cer"] = -df["residual_x_cer"]/math.tan(ang_horz)


        coordZ_resX_hist = ROOT.TH1D("CoordZ_residualX_{0}GeV".format(energy), "Z coordinate (through X residual) ("+str(energy)+" GeV); Z [mm]; Counts", 100,  0,1800)
        coordZ_resY_hist = ROOT.TH1D("CoordZ_residualY_{0}GeV".format(energy), "Z coordinate (through Y residual) ("+str(energy)+" GeV); Z [mm]; Counts", 100,  0,1800)

        for x, y in zip(df["z_residual_x_sci"], df["z_residual_y_sci"]):
            coordZ_resX_hist.Fill(x)
            coordZ_resY_hist.Fill(y)


        z_mean.append(coordZ_resY_hist.GetMean()); z_mean_err.append(coordZ_resY_hist.GetMeanError()*10)
        #z_mean.append(coordZ_resY_hist.GetMean()); z_mean_err.append(coordZ_resY_hist.GetRMS())
        # Get the bin with the highest content (most probable bin)
        #mpv_bin = coordZ_resY_hist.GetMaximumBin()
        #mpv_val = coordZ_resY_hist.GetXaxis().GetBinCenter(mpv_bin)        
        #z_mean.append(mpv_val)
        #z_mean_err.append(coordZ_resY_hist.GetRMS()/np.sqrt(coordZ_resY_hist.GetEntries()))

        cCoordZ_X = ROOT.TCanvas("cCoordZ_X{0}GeV".format(energy), "cCoordZ_X{0}".format(energy), 600, 600); #cCoordZ_X.SetLogy(1)
        coordZ_resX_hist.Draw()
        cCoordZ_X.SaveAs("Zcoord_residualX{0}GeV.png".format(energy))
        cCoordZ_Y = ROOT.TCanvas("cCoordZ_Y{0}GeV".format(energy), "cCoordZ_Y{0}".format(energy), 600, 600); #cCoordZ_Y.SetLogy(1)
        cCoordZ_Y.SetLeftMargin(0.15); cCoordZ_Y.SetRightMargin(0.05); 
        cCoordZ_Y.SetLogy(1)
        coordZ_resY_hist.SetLineColor(ROOT.kMagenta+1); coordZ_resY_hist.SetFillColorAlpha(ROOT.kMagenta, 0.1); coordZ_resY_hist.SetLineWidth(2)
        coordZ_resY_hist.SetTitle("Centre-of-Gravity depth")
        coordZ_resY_hist.SetMaximum(coordZ_resY_hist.GetMaximum()*10)
        coordZ_resY_hist.Draw()
        leg = ROOT.TLegend(0.4, 0.78, 0.88, 0.88)
        leg.SetBorderSize(0); leg.SetFillColor(0); leg.SetTextSize(0.035)
        leg.AddEntry(coordZ_resY_hist, "{0} GeV Pions (S channel)".format(energy))
        leg.Draw()
        cCoordZ_Y.SaveAs("Zcoord_residualY{0}GeV.pdf".format(energy))



        GetAttenuationCorrection(df)
        energyS_attenuation_hist = ROOT.TH1D("energyS_AttenuationCorrection_{0}GeV".format(energy), "energyS (Attenuation Correction) "+str(energy)+"GeV; E [GeV]; Counts", 100, 0., energy*1.7)
        energyC_attenuation_hist = ROOT.TH1D("energyC_AttenuationCorrection_{0}GeV".format(energy), "energyC (Attenuation Correction) "+str(energy)+"GeV; E [GeV]; Counts", 100, 0., energy*1.7)
        energyDR_attenuation_hist = ROOT.TH1D("energyDR_AttenuationCorrection_{0}GeV".format(energy), "energyDR (Attenuation Correction) "+str(energy)+"GeV; E [GeV]; Counts", 100, 0., energy*2)


        #############################################################
        # with the corrected scintillator and cerenkov energies
        # build the dual-readout one
        df["energyS_attenuation"] = df["energyS_attenuation"]
        df["energyC_attenuation"] = df["energyC_attenuation"]
        df["energyDR_attenuation"] = (df["energyS_attenuation"]-chi_value*df["energyC_attenuation"]) / (1-chi_value)/cont


        # remove late-initiating showers
        #df = df[df["z_residual_y_sci"]<1000]
        #df = df[df["z_residual_y_cer"]<1000]

        #print linearity from raw energy distribution: reassign energyS ->totPMTSene
        #df["energyS_attenuation"] = df["totPMTSene"]
        #df["energyC_attenuation"] = df["totPMTCene"]
        #df["energyDR_attenuation"] = df["totDRene"]




        for eneS, eneC, eneDR in zip(df["energyS_attenuation"], df["energyC_attenuation"], df["energyDR_attenuation"]):
            energyS_attenuation_hist.Fill(eneS)
            energyC_attenuation_hist.Fill(eneC)
            energyDR_attenuation_hist.Fill(eneDR)

        ROOT.gStyle.SetOptStat(1111)
        ROOT.gStyle.SetOptFit(111)

        cEneSci_attenuation = ROOT.TCanvas("cEneS_attenuation{0}GeV".format(energy), "cEneS_attenuation{0}".format(energy), 600, 600)
        #energyS_attenuation_hist.Draw()

        # Plot Sci Energy
        #cEneSci_attenuation = ROOT.TCanvas("cSciEnergy{0}".format(energy), "cSciEnergy{0}".format(energy), 600, 600)
        cEneSci_attenuation.SetLeftMargin(0.13); cEneSci_attenuation.SetRightMargin(0.05)
        energyS_attenuation_hist.Fit("gaus")
        energyS_attenuation_hist.Fit("gaus", "", "", energyS_attenuation_hist.GetFunction("gaus").GetParameter(1)-1.5*energyS_attenuation_hist.GetFunction("gaus").GetParameter(2), energyS_attenuation_hist.GetFunction("gaus").GetParameter(1)+1.5*energyS_attenuation_hist.GetFunction("gaus").GetParameter(2))
        energyS_attenuation_hist.GetFunction("gaus").SetLineColor(ROOT.kRed+1); energyS_attenuation_hist.GetFunction("gaus").SetLineWidth(3); energyS_attenuation_hist.SetFillColorAlpha(ROOT.kRed, 0.1)
        energyS_attenuation_hist.SetLineWidth(3); energyS_attenuation_hist.SetLineColor(ROOT.kRed+1)
        energyS_attenuation_hist.SetTitle("S energy (attenuation correction, {0} GeV)".format(energy))
        energyS_attenuation_hist.Draw("")
        str_S = r"Corrected: #mu = " + str( round(energyS_attenuation_hist.GetFunction("gaus").GetParameter(1), 3) ) + r" #sigma = " + str( round(energyS_attenuation_hist.GetFunction("gaus").GetParameter(2), 3) )         
        legend = ROOT.TLegend(0.15, 0.8, 0.4, 0.9);
        #legend.AddEntry(HistScorrected, "SPMT/containment", "l"); 
        legend = ROOT.TLegend(0.15, 0.75, 0.6, 0.9); 
        legend.AddEntry(energyS_attenuation_hist, str_S, "l")
        legend.SetFillStyle(0) 
        legend.SetFillColor(0)   
        legend.SetBorderSize(0)  
        legend.SetTextSize(0.035); 
        cEneSci_attenuation.SaveAs("SciEnergy_AttenuationCorrection{0}GeV.pdf".format(energy))



        cEneCer_attenuation = ROOT.TCanvas("cEneC_attenuation{0}GeV".format(energy), "cEneC_attenuation{0}".format(energy), 600, 600)
        #energyC_attenuation_hist.Draw()
        cEneCer_attenuation.SetLeftMargin(0.13); cEneCer_attenuation.SetRightMargin(0.05)
        energyC_attenuation_hist.Fit("gaus")
        energyC_attenuation_hist.Fit("gaus", "", "", energyC_attenuation_hist.GetFunction("gaus").GetParameter(1)-1.5*energyC_attenuation_hist.GetFunction("gaus").GetParameter(2), energyC_attenuation_hist.GetFunction("gaus").GetParameter(1)+1.5*energyC_attenuation_hist.GetFunction("gaus").GetParameter(2))
        energyC_attenuation_hist.GetFunction("gaus").SetLineColor(ROOT.kBlue+1); energyC_attenuation_hist.GetFunction("gaus").SetLineWidth(3); energyC_attenuation_hist.SetFillColorAlpha(ROOT.kBlue, 0.1)
        energyC_attenuation_hist.SetLineWidth(3); energyC_attenuation_hist.SetLineColor(ROOT.kBlue+1)
        energyC_attenuation_hist.SetTitle("C energy (attenuation correction, {0} GeV)".format(energy))
        energyC_attenuation_hist.Draw("")
        str_S = r"Corrected: #mu = " + str( round(energyC_attenuation_hist.GetFunction("gaus").GetParameter(1), 3) ) + r" #sigma = " + str( round(energyC_attenuation_hist.GetFunction("gaus").GetParameter(2), 3) )         
        legend = ROOT.TLegend(0.15, 0.8, 0.4, 0.9);
        #legend.AddEntry(HistScorrected, "SPMT/containment", "l"); 
        legend = ROOT.TLegend(0.15, 0.75, 0.6, 0.9); 
        legend.AddEntry(energyC_attenuation_hist, str_S, "l")
        legend.SetFillStyle(0)  
        legend.SetFillColor(0)   
        legend.SetBorderSize(0)  
        legend.SetTextSize(0.035); 
        #legend.Draw("same")
        cEneCer_attenuation.SaveAs("CerEnergy_AttenuationCorrection{0}GeV.pdf".format(energy))
         
        
        cEneDR_attenuation = ROOT.TCanvas("cEneDR_attenuation{0}GeV".format(energy), "cEneDR_attenuation{0}".format(energy), 600, 600)
        ##energyDR_attenuation_hist.Fit("gaus")
        #mean1 = energyDR_attenuation_hist.GetFunction("gaus").GetParameter(1); rms1 = energyDR_attenuation_hist.GetFunction("gaus").GetParameter(2); 
        #energyDR_attenuation_hist.Fit("gaus", "", "", mean1 - 2*rms1, mean1 + 2*rms1)
        #energyDR_attenuation_hist.Draw()
        cEneDR_attenuation.SetLeftMargin(0.13); cEneDR_attenuation.SetRightMargin(0.05)
        energyDR_attenuation_hist.Fit("gaus")
        energyDR_attenuation_hist.Fit("gaus", "", "", energyDR_attenuation_hist.GetFunction("gaus").GetParameter(1)-1.5*energyDR_attenuation_hist.GetFunction("gaus").GetParameter(2), energyDR_attenuation_hist.GetFunction("gaus").GetParameter(1)+1.5*energyDR_attenuation_hist.GetFunction("gaus").GetParameter(2))
        energyDR_attenuation_hist.GetFunction("gaus").SetLineColor(ROOT.kGreen+1); energyDR_attenuation_hist.GetFunction("gaus").SetLineWidth(3); energyDR_attenuation_hist.SetFillColorAlpha(ROOT.kGreen, 0.1)
        energyDR_attenuation_hist.SetLineWidth(3); energyDR_attenuation_hist.SetLineColor(ROOT.kGreen+1)
        energyDR_attenuation_hist.SetTitle("DR energy (attenuation correction, {0} GeV)".format(energy))
        energyDR_attenuation_hist.Draw("")
        str_S = r"Corrected: #mu = " + str( round(energyDR_attenuation_hist.GetFunction("gaus").GetParameter(1), 3) ) + r" #sigma = " + str( round(energyDR_attenuation_hist.GetFunction("gaus").GetParameter(2), 3) )         
        legend = ROOT.TLegend(0.15, 0.8, 0.4, 0.9);
        #legend.AddEntry(HistScorrected, "SPMT/containment", "l"); 
        legend = ROOT.TLegend(0.15, 0.75, 0.6, 0.9); 
        legend.AddEntry(energyDR_attenuation_hist, str_S, "l")
        legend.SetFillStyle(0)  # 0 means fully transparent
        legend.SetFillColor(0)   # Ensure no background color
        legend.SetBorderSize(0)   # Thin border around the legend
        legend.SetTextSize(0.035); 
        cEneDR_attenuation.SaveAs("DREnergy_AttenuationCorrection{0}GeV.pdf".format(energy))

        DrawFem(energy, df["energyS_attenuation"], df["energyC_attenuation"], "S", "C", "After attenuation correction", "HistFemAttenuation")
        DrawFem(energy, df["energyDR_attenuation"], df["energyC_attenuation"], "E_{reco}", "C ", "After attenuation correction", "HistFemDualReadoutCorrected")

        # print energy with Z information obtained through barycenter
        #MeanVec_S.append(scienehist.GetMean()); MeanErrVec_S.append(scienehist.GetMean()/np.sqrt(2*scienehist.GetEntries())); RmsVec_S.append(scienehist.GetRMS()); RmsErrVec_S.append(scienehist.GetRMS()/np.sqrt(2*scienehist.GetEntries()))
        #MeanVec_C.append(cerenehist.GetMean()); MeanErrVec_C.append(cerenehist.GetMean()/np.sqrt(2*cerenehist.GetEntries())); RmsVec_C.append(cerenehist.GetRMS()); RmsErrVec_C.append(cerenehist.GetRMS()/np.sqrt(2*cerenehist.GetEntries()))        
        #MeanVec_Comb.append(drenehist.GetMean()); MeanErrVec_Comb.append(drenehist.GetMean()/np.sqrt(2*drenehist.GetEntries())); RmsVec_Comb.append(drenehist.GetRMS()); RmsErrVec_Comb.append(drenehist.GetRMS()/np.sqrt(2*drenehist.GetEntries()))        



        # print energy with Z information obtained through barycenter
        MeanVec_S.append(energyS_attenuation_hist.GetMean()); MeanErrVec_S.append(energyS_attenuation_hist.GetMean()/np.sqrt(2*energyS_attenuation_hist.GetEntries())); RmsVec_S.append(energyS_attenuation_hist.GetRMS()); RmsErrVec_S.append(2*energyS_attenuation_hist.GetRMS()/np.sqrt(2*energyS_attenuation_hist.GetEntries()))
        MeanVec_C.append(energyC_attenuation_hist.GetMean()); MeanErrVec_C.append(energyC_attenuation_hist.GetMean()/np.sqrt(2*energyC_attenuation_hist.GetEntries())); RmsVec_C.append(energyC_attenuation_hist.GetRMS()); RmsErrVec_C.append(2*energyC_attenuation_hist.GetRMS()/np.sqrt(2*energyC_attenuation_hist.GetEntries()))        
        # print energy parameters with DR energy built after individual correction of the S, C channels 
        #MeanVec_Comb.append(energyDR_attenuation_hist.GetFunction("gaus").GetParameter(1)); MeanErrVec_Comb.append(energyDR_attenuation_hist.GetFunction("gaus").GetParError(1)); RmsVec_Comb.append(energyDR_attenuation_hist.GetFunction("gaus").GetParameter(2)); RmsErrVec_Comb.append(2*energyDR_attenuation_hist.GetFunction("gaus").GetParError(2))
        MeanVec_Comb.append(energyDR_attenuation_hist.GetMean()); MeanErrVec_Comb.append(energyDR_attenuation_hist.GetMean()/np.sqrt(2*energyDR_attenuation_hist.GetEntries())); RmsVec_Comb.append(energyDR_attenuation_hist.GetRMS()); RmsErrVec_Comb.append(2*energyDR_attenuation_hist.GetRMS()/np.sqrt(2*energyDR_attenuation_hist.GetEntries()))        




        cBaryS = ROOT.TCanvas("cBaryTime{0}".format(energy),"cBaryS{0}".format(energy), 1400, 1200 )
        BaryTimeSciHist.SetLineColor(ROOT.kRed+1); BaryTimeSciHist.SetLineWidth(2)
        BaryTimeCerHist.SetLineColor(ROOT.kBlue+1); BaryTimeCerHist.SetLineWidth(2)
        BaryTimeSciHist.Draw()
        BaryTimeCerHist.Draw("same")
        leg =  ROOT.TLegend(0.7, 0.7, 0.9, 0.9)
        leg.AddEntry(BaryTimeSciHist, "Time Barycenter S channel", "l")
        leg.AddEntry(BaryTimeCerHist, "Time Barycenter C channel", "l")
        cBaryS.SaveAs("TimeBarycenter_{0}GeV.png".format(energy))



        # Get the bin with the highest content (most probable bin)
        mp_bin_baryS = BaryTimeSciHist.GetMaximumBin()
        mpv_baryS = BaryTimeSciHist.GetXaxis().GetBinCenter(mp_bin_baryS)
        mp_bin_baryC = BaryTimeCerHist.GetMaximumBin()
        mpv_baryC = BaryTimeCerHist.GetXaxis().GetBinCenter(mp_bin_baryC)

        
        
        # plot TDC profiles and return
        # profile using truth energy
        #DReneStdcProf, DReneCtdcProf, ScieneStdcProf, CereneCtdcProf, fDReneStdc, fDReneCtdc, fScieneStdc, fCereneCtdc = GetTDCProfiles(df, energy)
        # profile using most probable values of the three channels
        DReneStdcProf, DReneCtdcProf, ScieneStdcProf, CereneCtdcProf, fDReneStdc, fDReneCtdc, fScieneStdc, fCereneCtdc = GetTDCProfilesMPV(df, energy, mpv_sci, mpv_cer, mpv_dr, min_tdc_calib_sci, max_tdc_calib_sci, min_tdc_calib_cer, max_tdc_calib_cer)

        #def GetProfileFit(data, energy, funcname, varx, vary, nbinsX, xmin, xmax, profname, labelX, labelY, fitmin, fitmax):
        timeBarySciProf, timeBaryCerProf, fBarySci, fBaryCer = GetTimeBarycenterProfiles(df, energy, mpv_sci, mpv_cer, min_tdc_calib_sci, max_tdc_calib_sci, min_tdc_calib_cer, max_tdc_calib_cer)


        dfs.append(df)
        DrawFem(energy, df["totPMTSene"], df["totPMTCene"], "totPMTSene", "totPMTCene", "Before attenuation correction", "HistFemPMT")
        

        DReneTdcFitSvec.append(fDReneStdc); DReneTdcFitCvec.append(fDReneCtdc);  DReneProfSvec.append(DReneStdcProf); DReneProfCvec.append(DReneCtdcProf)
        # append S/C energy over S/C tdcs
        #SciTdcFitvec.append(fScieneStdc); CerTdcFitvec.append(fCereneCtdc); SciTdcProfvec.append(ScieneStdcProf); CerTdcProfvec.append(CereneCtdcProf)
        #test: change  tdc11 with barycenter
        SciTdcFitvec.append(fBarySci); CerTdcFitvec.append(fBaryCer); SciTdcProfvec.append(timeBarySciProf); CerTdcProfvec.append(timeBaryCerProf)
        # END first loop with parametrization extraction 
        




    # store profile of Sci, Cer energy over TDC value
    # store profile of DR energy over S/C tower 11 tdc value

    # comment since I'm only using 40 GeV parametrisation
    # extract TDC parametrisation for dual-readout energy at 40 GeV
    fDReneSciTdc20  = np.vectorize(DReneTdcFitSvec[0].Eval); fDReneCerTdc20  = np.vectorize(DReneTdcFitCvec[0].Eval)
    fDReneSciTdc40  = np.vectorize(DReneTdcFitSvec[1].Eval); fDReneCerTdc40  = np.vectorize(DReneTdcFitCvec[1].Eval)
    fDReneSciTdc60  = np.vectorize(DReneTdcFitSvec[2].Eval); fDReneCerTdc60  = np.vectorize(DReneTdcFitCvec[2].Eval)
    fDReneSciTdc80  = np.vectorize(DReneTdcFitSvec[3].Eval); fDReneCerTdc80  = np.vectorize(DReneTdcFitCvec[3].Eval)
    fDReneSciTdc100  = np.vectorize(DReneTdcFitSvec[4].Eval); fDReneCerTdc100  = np.vectorize(DReneTdcFitCvec[4].Eval)
    fDReneSciTdc120  = np.vectorize(DReneTdcFitSvec[5].Eval); fDReneCerTdc120  = np.vectorize(DReneTdcFitCvec[5].Eval)


    # extract tdc parametrisation for Sci and Cer energy at 40 GeV
    fSciTdc20  = np.vectorize(SciTdcFitvec[0].Eval); fCerTdc20  = np.vectorize(CerTdcFitvec[0].Eval)
    fSciTdc40  = np.vectorize(SciTdcFitvec[1].Eval); fCerTdc40  = np.vectorize(CerTdcFitvec[1].Eval)
    fSciTdc60  = np.vectorize(SciTdcFitvec[2].Eval); fCerTdc60  = np.vectorize(CerTdcFitvec[2].Eval)
    fSciTdc80  = np.vectorize(SciTdcFitvec[3].Eval); fCerTdc80  = np.vectorize(CerTdcFitvec[3].Eval)
    fSciTdc100  = np.vectorize(SciTdcFitvec[4].Eval); fCerTdc100  = np.vectorize(CerTdcFitvec[4].Eval)
    fSciTdc120  = np.vectorize(SciTdcFitvec[5].Eval); fCerTdc120  = np.vectorize(CerTdcFitvec[5].Eval)


    # Store in an array
    fDReneSciTdcVec = []; fDReneCerTdcVec = []; fSciTdcVec = []; fCerTdcVec =  []
    fDReneSciTdcVec.append(fDReneSciTdc20); fDReneCerTdcVec.append(fDReneCerTdc20); fSciTdcVec.append(fSciTdc20); fCerTdcVec.append(fCerTdc20)
    fDReneSciTdcVec.append(fDReneSciTdc40); fDReneCerTdcVec.append(fDReneCerTdc40); fSciTdcVec.append(fSciTdc40); fCerTdcVec.append(fCerTdc40)
    fDReneSciTdcVec.append(fDReneSciTdc60); fDReneCerTdcVec.append(fDReneCerTdc60); fSciTdcVec.append(fSciTdc60); fCerTdcVec.append(fCerTdc60)
    fDReneSciTdcVec.append(fDReneSciTdc80); fDReneCerTdcVec.append(fDReneCerTdc80); fSciTdcVec.append(fSciTdc80); fCerTdcVec.append(fCerTdc80)
    fDReneSciTdcVec.append(fDReneSciTdc100); fDReneCerTdcVec.append(fDReneCerTdc100); fSciTdcVec.append(fSciTdc100); fCerTdcVec.append(fCerTdc100)
    fDReneSciTdcVec.append(fDReneSciTdc120); fDReneCerTdcVec.append(fDReneCerTdc120); fSciTdcVec.append(fSciTdc120); fCerTdcVec.append(fCerTdc120)



    binning_S = [0, 30, 60, 90]
    binning_C = [0, 30, 60, 90]
    #DrawEnergyHist(dfs, energies, binning_S, binning_C, "totPMTSene", "totPMTCene")

    
    # Read PMT noise
    noiseS, noiseC = GetPMTnoise()

    ROOT.gStyle.SetOptStat(11111)

    # START LOOP 
    # Correct reco energy given parametrizations obtain with previous loop
    for index, (energy, cont) in enumerate(zip(energies, exp_containment)):
        print("Index ", index, "\tUsing file with energy: ", energy)

        data = dfs[index]

        # get energy profile over TDC to be used
        DReneProfile = fDReneSciTdcVec[index]; ScieneProfile = fSciTdcVec[index]; CereneProfile = fCerTdcVec[index]
        #DReneProfile = fDReneSciTdcVec[2]; ScieneProfile = fSciTdcVec[2]; CereneProfile = fCerTdcVec[2]



        data["energyS_TdcCorrected"] = data["totPMTSene"]/ScieneProfile(data["TDC_TS11"])/cont
        data["energyC_TdcCorrected"] = data["totPMTCene"]/CereneProfile(data["TDC_TC11"])/cont
        data["energyDR_TdcCorrected"] = np.select((data["totDRene"]>=0), data["totDRene"]/ScieneProfile(data["TDC_TS11"])/cont, default=data["totDRene_cont"])

        dfs[index] = data

    # END LOOP 




    ROOT.gStyle.SetOptStat(11111)

    # START LOOP
    # Now All considered corrections have been added to dataframe
    # Plot before/after correction distributions

    for index, (energy, cont) in enumerate(zip(energies, exp_containment)):
        print("Index ", index, "\tUsing file with energy: ", energy)

        data = dfs[index]

        min_tdc_calib_sci = data['TDC_TS11'].mean() - 7*data['TDC_TS11'].std()
        min_tdc_calib_cer = data['TDC_TC11'].mean() - 7*data['TDC_TC11'].std()
        max_tdc_calib_sci = data['TDC_TS11'].mean() + 7*data['TDC_TS11'].std()
        max_tdc_calib_cer = data['TDC_TC11'].mean() + 7*data['TDC_TC11'].std()





        ########### Colz/Profile Plots  ###############
        ROOT.gStyle.SetOptStat(0); ROOT.gStyle.SetOptFit(0)
        # Check barycenter correction: profile with time
        myOutfile = "DREnergyProfileOverBarycenter_{0}GeV.png".format(energy); labelPlot= "DR Energy (Barycenter correction) Vs Z barycenter ({0} GeV)".format(energy)
        varX = data["z_residual_y_sci"]; varY = data["energyDR_attenuation"]/energy; title = "cProfDREattenuation_TDCTS11"; labelX = "Z position [mm]"; labelY = "DR Energy [GeV]"
        nbinX = 50; xmin = 0.; xmax = 2000.; nbinY = 30; ymin = 0.; ymax = 1.4
        title = "cDReneZbarycenterSprofile"
        DrawProfPlot(myOutfile, title, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, ymin, ymax)
 
        # Check barycenter profile with Sci energy
        myOutfile = "SciEnergyProfileBarycenterZ_{0}GeV.png".format(energy); labelPlot= "S energy (corrected) Vs Z barycenter ({0} GeV)".format(energy)
        varX = data["z_residual_y_sci"]; varY = data["energyS_attenuation"]/energy; title = "cProfScieneBaryZ"; labelX = "Z position [mm]"; labelY = "totPMTSene [GeV]"
        nbinX = 50; xmin = -500.; xmax = 1600.; nbinY = 30; ymin = 0.; ymax = 1.4
        title = "cScieneZbarycenter"
        DrawProfPlot(myOutfile, title, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, ymin, ymax)

        # Check barycenter profile with Cer energy
        myOutfile = "CerEnergyProfileBarycenterZ_{0}GeV.png".format(energy); labelPlot= "C Energy (corrected) Vs Z barycenter ({0} GeV)".format(energy)
        varX = data["z_residual_y_cer"]; varY = data["energyC_attenuation"]/energy; title = "cProfScieneBaryZ"; labelX = "Z position [mm]"; labelY = "totPMTCene [GeV]"
        nbinX = 50; xmin = -500.; xmax = 1600.; nbinY = 50; ymin = 0.; ymax = 1.4
        title = "cCereneZbarycenter"
        DrawProfPlot(myOutfile, title, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, ymin, ymax)

 
        # Check barycenter profile with Sci energy (uncorrected)
        myOutfile = "totPMTSeneProfileBarycenterZ_{0}GeV.png".format(energy); labelPlot= "totPMTSene Vs Z barycenter ({0} GeV)".format(energy)
        varX = data["z_residual_y_sci"]; varY = data["totPMTSene"]/energy; title = "cProftotPMTSeneBaryZ"; labelX = "Z position [mm]"; labelY = "totPMTSene [GeV]"
        nbinX = 50; xmin = -500.; xmax = 1600.; nbinY = 30; ymin = 0.; ymax = 1.4
        title = "cScieneZbarycenter"
        DrawProfPlot(myOutfile, title, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, ymin, ymax)

        # SciEne Plot before and after asymmetry correction
        myOutfile = "ScieneDepthProfiles_{0}GeV.pdf".format(energy); title = "cProfDepthScieneComparison";
        varX = data["z_residual_y_sci"]; varY1 = data["totPMTSene"]; varY2 = data["energyS_attenuation"]; labelPlot1 = "S energy over depth ({0} GeV)".format(energy); labelPlot2 = labelPlot1
        labelX = "CoG Depth [mm]"; labelY = "Energy [GeV]"; leg = ROOT.TLegend(0.18, 0.7, 0.48, 0.88); legtex1 = "Before correction"; legtex2 = "After correction" 
        nbinX = 50; xmin = 0; xmax = 1700; nbinY = 50; ymin = energy-np.sqrt(energy)*6; ymax = energy+np.sqrt(energy)*3
        Draw2ProfPlot(energy, myOutfile, title, varX, varY1, varY2, labelPlot1, labelPlot2, labelX, labelY, nbinX, xmin, xmax, ymin, ymax, leg, legtex1, legtex2, markerColor1=ROOT.kRed, markerColor2=ROOT.kRed+2)

        # CerEne Plot before and after asymmetry correction
        myOutfile = "CereneDepthProfiles_{0}GeV.pdf".format(energy); title = "cProfDepthCereneComparison";
        varX = data["z_residual_y_cer"]; varY1 = data["totPMTCene"]; varY2 = data["energyC_attenuation"]; labelPlot1 = "C energy over depth ({0} GeV)".format(energy); labelPlot2 = labelPlot1
        labelX = "CoG Depth [mm]"; labelY = "Energy [GeV]"; leg = ROOT.TLegend(0.18, 0.7, 0.48, 0.88); legtex1 = "Before correction"; legtex2 = "After correction" 
        nbinX = 50; xmin = 0; xmax = 1700; nbinY = 50; ymin = energy-np.sqrt(energy)*6; ymax = energy+np.sqrt(energy)*3
        Draw2ProfPlot(energy, myOutfile, title, varX, varY1, varY2, labelPlot1, labelPlot2, labelX, labelY, nbinX, xmin, xmax, ymin, ymax, leg, legtex1, legtex2, markerColor1=ROOT.kBlue, markerColor2=ROOT.kBlue+2)


        # DREne Plot before and after asymmetry correction
        myOutfile = "DReneDepthProfiles_{0}GeV.pdf".format(energy); title = "cProfDepthScieneComparison";
        varX = data["z_residual_y_sci"]; varY1 = data["totDRene_cont"]; varY2 = data["energyDR_attenuation"]; labelPlot1 = "DR energy over depth ({0} GeV)".format(energy); labelPlot2 = labelPlot1
        labelX = "CoG Depth [mm]"; labelY = "Energy [GeV]"; leg = ROOT.TLegend(0.18, 0.7, 0.48, 0.88); legtex1 = "Before correction"; legtex2 = "After correction" 
        nbinX = 50; xmin = 0; xmax = 1700; nbinY = 50; ymin =energy+np.sqrt(energy)*6; ymax = energy+np.sqrt(energy)*3
        Draw2ProfPlot(energy, myOutfile, title, varX, varY1, varY2, labelPlot1, labelPlot2, labelX, labelY, nbinX, xmin, xmax, ymin, ymax, leg, legtex1, legtex2, markerColor1=ROOT.kGreen, markerColor2=ROOT.kGreen+2)



       # Check barycenter profile with Sci energy (uncorrected)
        myOutfile = "totPMTDReneProfileBarycenterZ_{0}GeV.png".format(energy); labelPlot= "totPMTDRene Vs Z barycenter ({0} GeV)".format(energy)
        varX = data["z_residual_y_sci"]; varY = data["totDRene"]/energy; title = "cProftotPMTDReneBaryZ"; labelX = "Z position [mm]"; labelY = "totPMTDRene [GeV]"
        nbinX = 50; xmin = -500.; xmax = 1600.; nbinY = 30; ymin = 0.; ymax = 1.4
        title = "cDReneZbarycenter"
        DrawProfPlot(myOutfile, title, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, ymin, ymax)


        # Check barycenter profile with Cer energy (uncorrected)
        myOutfile = "totPMTCeneProfileBarycenterZ_{0}GeV.png".format(energy); labelPlot= "totPMTCene Vs Z barycenter ({0} GeV)".format(energy)
        varX = data["z_residual_y_cer"]; varY = data["totPMTCene"]/energy; title = "cProftotPMTCeneBaryZ"; labelX = "Z position [mm]"; labelY = "totPMTCene [GeV]"
        nbinX = 50; xmin = -500.; xmax = 1600.; nbinY = 50; ymin = 0.; ymax = 1.4
        title = "cCereneZbarycenter"
        DrawProfPlot(myOutfile, title, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, ymin, ymax)


        # colz Z coordinate estimated through shower barycenter, and time 
        myOutfile = "ZbarycenterVsTimeTS11Colz_{0}GeV.png".format(energy); labelPlot= "Z barycenter Vs Time {0} GeV".format(energy)
        varX = data["TDC_TS11"]; varY = data["z_residual_y_sci"]; title = "cColzZbaryTDCTS11"; labelX = "TDC_TS11 (ns)"; labelY = "Z barycenter (mm)"
        nbinX = 500; xmin = min_tdc_calib_sci; xmax = max_tdc_calib_sci; nbinY = 50; ymin = -500.; ymax = 2000.
        DrawColzPlot(myOutfile, title, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, nbinY, ymin, ymax)



        # colz Z coordinate estimated through shower barycenter, and time 
        myOutfile = "ZbarycenterVsYDWC2Colz_{0}GeV.png".format(energy); labelPlot= "Z barycenter Vs Time {0} GeV".format(energy)
        varX = data["YDWC2"]; varY = data["bary_y_sci"]; title = "cColzZbaryYDWC2"; labelX = "YDWC2 [mm]"; labelY = "barycenter Y (mm)"
        nbinX = 500; xmin = -20; xmax = 20; nbinY = 50; ymin = -50.; ymax = 50.
        DrawColzPlot(myOutfile, title, varX, varY, labelPlot, labelX, labelY, nbinX, xmin, xmax, nbinY, ymin, ymax)




        # Fill histograms with corrected energy values
        HistScorrected = ROOT.TH1D("HistScorrected_{0}GeV".format(energy), "totPMTSene/avg_containment ({0}GeV); E [GeV]; Counts".format(energy), 100, 0., energy+0.7*energy)
        #HistScorrected = ROOT.TH1D("HistSraw_{0}GeV".format(energy), "totPMTSene ({0}GeV); E [GeV]; Counts".format(energy), 100, energy-0.7*energy, energy+0.7*energy)
        HistScorrected_Tdc = ROOT.TH1D("HistStdccorrected_{0}GeV".format(energy), "totPMTSene/avg_containment (Corrected with timing, {0}GeV); E [GeV]; Counts".format(energy), 100, 0., energy+0.7*energy)


        # Fill histograms with corrected energy values
        HistCcorrected = ROOT.TH1D("HistCcorrected_{0}GeV".format(energy), "totPMTCene/avg_containment ({0}GeV); E [GeV]; Counts".format(energy), 100, 0., energy+0.7*energy)
        #HistCcorrected = ROOT.TH1D("HistCraw_{0}GeV".format(energy), "totPMTCene ({0}GeV); E [GeV]; Counts".format(energy), 100, energy-0.7*energy, energy+0.7*energy)
        HistCcorrected_Tdc = ROOT.TH1D("HistCtdccorrected_{0}GeV".format(energy), "totPMTCene/avg_containment (Corrected with timing, {0}GeV); E [GeV]; Counts".format(energy), 100, 0., energy+0.7*energy)

        # Fill histograms with corrected energy values
        HistCombCorrected = ROOT.TH1D("HistCombcorrected_{0}GeV".format(energy), r"(S-#chi C)/(1-#chi)/avg_containment  ({0}GeV); E [GeV]; Counts".format(energy), 100, 0., energy+0.7*energy)
        HistComb = ROOT.TH1D("HistComb_{0}GeV".format(energy), r"(S-#chi C)/(1-#chi) ({0}GeV); E [GeV]; Counts".format(energy), 100, 0., energy+0.7*energy)

        # corrected energy for TDCs
        #HistCombCorrected_tdc = ROOT.TH1D("HistDRene_TdcCorrected_{0}GeV".format(energy), r"(S-#chi C)/(1-#chi)/avg_containment (CorrectedTDC, {0}GeV); E [GeV]; Counts".format(energy), 100, energy-0.7*energy, energy+0.7*energy)








        ###################################################################
        ######  END PLOTTING  #############
        ###################################





        #####################################################
        ##### START PRINTING ENERGY RESPONSE PARAMETERS #####
        #####################################################

        #TdcCut = 7
        mean_S = data['TDC_TS11'].mean(); rms_S = data['TDC_TS11'].std()
        mean_C = data['TDC_TC11'].mean(); rms_C = data['TDC_TC11'].std()
        # Filter only events with time close to mean 
        #data = data[ (np.abs(data["TDC_TS11"]-15)<TdcCut )]
        #data = data[ (np.abs(data["TDC_TC11"]-15)<TdcCut )]

        data = data[ (data['TDC_TS11'] >= mean_S - 2*rms_S ) & (data['TDC_TS11'] <= mean_S + 2*rms_S ) ]
        data = data[ (data['TDC_TC11'] >= mean_C - 2*rms_C ) & (data['TDC_TC11'] <= mean_C + 2*rms_C ) ]
 

        # Combining TDC corrections
 
        HistDRTdc2 = ROOT.TH1D("HistDRTdc2_{0}GeV".format(energy), r"reco E_DR (built with S and C corrected with timing, {0}GeV); E [GeV]; Counts".format(energy), 100, 0., energy+0.7*energy)



        for pmtS, pmtC, eneDR_cont, eneDR_corrected in zip(data["pmtS_cont"].values, data["pmtC_cont"].values, data["totDRene_cont"].values, data["energyDR_TdcCorrected"]):
            HistScorrected.Fill(pmtS)
            HistCcorrected.Fill(pmtC)
            #HistComb.Fill(eneDR_cont)
            #HistCombCorrected.Fill(eneDR_cont)
            #HistCombCorrected_tdc.Fill(eneDR_corrected)



        for eneS, eneC in zip(data["energyS_TdcCorrected"], data["energyC_TdcCorrected"]):
            HistScorrected_Tdc.Fill(eneS)
            HistCcorrected_Tdc.Fill(eneC)
            HistDRTdc2.Fill((eneS-chi_value*eneC)/(1-chi_value) )


        # sanity check
        totPMTCeneHist = ROOT.TH1D("totPMTCeneHist_{0}GeV".format(energy), "totPMTCene ({0}GeV); E [GeV]; Counts".format(energy), 100, 0., energy+0.7*energy)
        for pmtC in data["totPMTCene"].values:
            totPMTCeneHist.Fill(pmtC)



        
        # Fit S energy before and after correction
        HistScorrected.Fit("gaus", "Q")
        ftotPMTSeneFit = HistScorrected.GetFunction("gaus") 
        HistCcorrected.Fit("gaus", "Q")
        ftotPMTCeneFit = HistCcorrected.GetFunction("gaus")

        HistScorrected_Tdc.Fit("gaus", "Q")
        fScieneFitCorrected_tdc = HistScorrected_Tdc.GetFunction("gaus")
        
        HistCcorrected_Tdc.Fit("gaus", "Q")
        fCereneFitCorrected_tdc = HistCcorrected_Tdc.GetFunction("gaus")


        HistDRTdc2.Fit("gaus", "Q")
        fHistDRTdc2Fit = HistDRTdc2.GetFunction("gaus")



        #ROOT.gStyle.SetOptFit(111)
        ROOT.gStyle.SetOptFit(1111)
        ROOT.gStyle.SetOptStat(11111)

        print("\n Check pre-fit\n")

        # refit within -1.5 and +3 sigma
        HistScorrected.Fit("gaus", "Q", "", ftotPMTSeneFit.GetParameter(1)-2*ftotPMTSeneFit.GetParameter(2), ftotPMTSeneFit.GetParameter(1)+2*ftotPMTSeneFit.GetParameter(2)) 
        HistCcorrected.Fit("gaus", "Q", "", ftotPMTCeneFit.GetParameter(1)-2*ftotPMTCeneFit.GetParameter(2), ftotPMTCeneFit.GetParameter(1)+2*ftotPMTCeneFit.GetParameter(2)) 
        #HistComb.Fit("gaus", "Q", "", fDReneFit.GetParameter(1)-2*fDReneFit.GetParameter(2), fDReneFit.GetParameter(1)+2*fDReneFit.GetParameter(2)) 
        # Fit S and C distributions with gausssian between +- n sigmas
        HistScorrected_Tdc.Fit("gaus", "Q", "", fScieneFitCorrected_tdc.GetParameter(1)-2*fScieneFitCorrected_tdc.GetParameter(2), fScieneFitCorrected_tdc.GetParameter(1)+2*fScieneFitCorrected_tdc.GetParameter(2))
        HistCcorrected_Tdc.Fit("gaus", "Q", "", fCereneFitCorrected_tdc.GetParameter(1)-2*fCereneFitCorrected_tdc.GetParameter(2), fCereneFitCorrected_tdc.GetParameter(1)+2*fCereneFitCorrected_tdc.GetParameter(2))

        # Fit S and C distributions with landau between +- n sigmas
        #HistScorrected_Tdc.Fit("landau", "Q", "", fScieneFitCorrected_tdc.GetParameter(1)-5*fScieneFitCorrected_tdc.GetParameter(2), fScieneFitCorrected_tdc.GetParameter(1)+5*fScieneFitCorrected_tdc.GetParameter(2))
        #HistCcorrected_Tdc.Fit("landau", "Q", "", fCereneFitCorrected_tdc.GetParameter(1)-5*fCereneFitCorrected_tdc.GetParameter(2), fCereneFitCorrected_tdc.GetParameter(1)+5*fCereneFitCorrected_tdc.GetParameter(2))


        HistDRTdc2.Fit("gaus", "Q", "", fHistDRTdc2Fit.GetParameter(1)-2*fHistDRTdc2Fit.GetParameter(2), fHistDRTdc2Fit.GetParameter(1)+2*fHistDRTdc2Fit.GetParameter(2)) 

        #HistDRTdc2.Fit("gaus", "Q", "", BestFitCombTdc2.GetParameter(1)-2*BestFitCombTdc2.GetParameter(2), BestFitCombTdc2.GetParameter(1)+2*BestFitCombTdc2.GetParameter(2)) 


        # Plot Sci Energy
        scihist = ROOT.TCanvas("cSciEnergy{0}".format(energy), "cSciEnergy{0}".format(energy), 1400, 1200)
        HistScorrected.SetLineColor(ROOT.kBlack)
        HistScorrected.SetLineWidth(2)
        HistScorrected.GetFunction("gaus").SetLineColor(ROOT.kBlack)
        HistScorrected_Tdc.GetFunction("gaus").SetLineColor(ROOT.kRed+1); HistScorrected_Tdc.GetFunction("gaus").SetLineWidth(2); HistScorrected.GetFunction("gaus").SetLineColor(ROOT.kBlack)
        #HistScorrected_Tdc.GetFunction("landau").SetLineColor(ROOT.kRed+1); HistScorrected_Tdc.GetFunction("landau").SetLineWidth(2)
        HistScorrected_Tdc.SetLineWidth(2); HistScorrected_Tdc.SetLineColor(ROOT.kRed)
        maximum = max(HistScorrected.GetMaximum(), HistScorrected_Tdc.GetMaximum())
        HistScorrected.SetMaximum(maximum*1.5)
        HistScorrected.Draw()
        HistScorrected_Tdc.Draw("same")
        str_rawS = r"pmtS/containment (raw): #mu = " + str( round(HistScorrected.GetFunction("gaus").GetParameter(1), 3) ) + r" #sigma = " + str( round(HistScorrected.GetFunction("gaus").GetParameter(2), 3) ) 
        str_tdcS = r"S energy (corrected with timing): #mu = " + str( round(HistScorrected_Tdc.GetFunction("gaus").GetParameter(1), 3) ) + r" #sigma = " + str( round(HistScorrected_Tdc.GetFunction("gaus").GetParameter(2), 3) )         
        #str_tdcS = r"S energy (corrected with timing): #mu = " + str( round(HistScorrected_Tdc.GetFunction("landau").GetParameter(1), 3) ) + r" #sigma = " + str( round(HistScorrected_Tdc.GetFunction("landau").GetParameter(2), 3) )         
        legend = ROOT.TLegend(0.15, 0.75, 0.6, 0.9)
        legend.AddEntry(HistScorrected, str_rawS, "l")
        legend.AddEntry(HistScorrected_Tdc, str_tdcS, "l")
        #legend.AddEntry(HistScorrected_Tdc, "S energy, corrected with timing", "l")
        # Make legend background transparent
        legend.SetFillStyle(0)  # 0 means fully transparent
        legend.SetFillColor(0)   # Ensure no background color
        legend.SetBorderSize(0)   # Thin border around the legend
        legend.SetTextSize(0.03); 
        legend.Draw("same")
        scihist.SaveAs("Scienehist{0}.png".format(energy))
        
        # Plot Cer Energy
        cerhist = ROOT.TCanvas("cCerEnergy{0}".format(energy), "cCerEnergy{0}".format(energy), 1400, 1200)
        HistCcorrected.SetLineColor(ROOT.kBlack)
        HistCcorrected.SetLineWidth(2)

        HistCcorrected.GetFunction("gaus").SetLineColor(ROOT.kBlack)
        maximum = HistCcorrected.GetMaximum()
        HistCcorrected.GetFunction("gaus").SetLineColor(ROOT.kBlack); HistCcorrected.GetFunction("gaus").SetLineWidth(2)
        HistCcorrected_Tdc.SetLineWidth(2); HistCcorrected_Tdc.SetLineColor(ROOT.kAzure+1); HistCcorrected_Tdc.GetFunction("gaus").SetLineWidth(2); HistCcorrected_Tdc.GetFunction("gaus").SetLineColor(ROOT.kBlue)
        #HistCcorrected_Tdc.SetLineWidth(2); HistCcorrected_Tdc.SetLineColor(ROOT.kAzure+1); HistCcorrected_Tdc.GetFunction("landau").SetLineWidth(2); HistCcorrected_Tdc.GetFunction("landau").SetLineColor(ROOT.kBlue)
        HistCcorrected.SetMaximum(maximum*1.5)
        HistCcorrected.GetXaxis().SetRangeUser(0., 1.5*energy)
        HistCcorrected.Draw()
        HistCcorrected_Tdc.Draw("same")
        totPMTCeneHist.Draw("same")

        str_rawC = r"pmtC/containment (raw): #mu = " + str( round(HistCcorrected.GetFunction("gaus").GetParameter(1), 3) ) + r" #sigma = " + str( round(HistCcorrected.GetFunction("gaus").GetParameter(2), 3) ) 
        str_tdcC = r"C energy (corrected with timing): #mu = " + str( round(HistCcorrected_Tdc.GetFunction("gaus").GetParameter(1), 3) ) + r" #sigma = " + str( round(HistCcorrected_Tdc.GetFunction("gaus").GetParameter(2), 3) ) 
        #str_tdcC = r"C energy (corrected with timing): #mu = " + str( round(HistCcorrected_Tdc.GetFunction("landau").GetParameter(1), 3) ) + r" #sigma = " + str( round(HistCcorrected_Tdc.GetFunction("landau").GetParameter(2), 3) ) 
        legend = ROOT.TLegend(0.15, 0.75, 0.6, 0.9)
        legend.AddEntry(HistCcorrected, str_rawC, "l"); 
        legend.AddEntry(HistCcorrected_Tdc, str_tdcC, "l")
        legend.AddEntry(totPMTCeneHist, "totPMTCene", "l")
        #legend.AddEntry(HistCcorrected_Tdc, "C energy, corrected with timing", "l")
        legend.SetFillStyle(0)  # 0 means fully transparent
        legend.SetFillColor(0)   # Ensure no background color
        legend.SetBorderSize(0)   # Thin border around the legend
        legend.SetTextSize(0.03); legend.Draw("same")
        cerhist.SaveAs("Cerenehist{0}.png".format(energy))
  



        # Get second fit in range (mean first fit +- rms first fit)

        BestFitS_Tdc = HistScorrected_Tdc.GetFunction("gaus")
        BestFitC_Tdc = HistCcorrected_Tdc.GetFunction("gaus")

        #BestFitS_Tdc = HistScorrected_Tdc.GetFunction("landau")
        #BestFitC_Tdc = HistCcorrected_Tdc.GetFunction("landau")

        BestFitCombTdc2 = HistDRTdc2.GetFunction("gaus")




        ROOT.gStyle.SetOptStat(11111)
        ROOT.gStyle.SetOptFit(1111)
        # Plot Histgram with dual-readout energies built after their corrections
        cDRAfterCorrection = ROOT.TCanvas("cDRAfterCorrections{0}".format(energy), "cDRAfterCorrections{0}".format(energy), 1400, 1200)
        HistDRTdc2.SetLineColor(ROOT.kBlack); HistDRTdc2.SetLineWidth(2)
        HistDRTdc2.GetFunction("gaus").SetLineColor(ROOT.kGreen+1); HistDRTdc2.GetFunction("gaus").SetLineWidth(2)   
        HistDRTdc2.Draw()
        #HistCombCorrected_tdc.Draw("same")
        #HistDR.Draw("same")
        cDRAfterCorrection.SaveAs("DReneAfterCorrections{0}.png".format(energy))


        #MeanVec_Comb.append(BestFitCombCorrected.GetParameter(1)); MeanErrVec_Comb.append(BestFitCombCorrected.GetParError(1)); RmsVec_Comb.append(BestFitCombCorrected.GetParameter(2)); RmsErrVec_Comb.append(BestFitCombCorrected.GetParError(2))
        #MeanVec_Comb.append(BestFitComb.GetParameter(1)); MeanErrVec_Comb.append(BestFitComb.GetParError(1)); RmsVec_Comb.append(BestFitComb.GetParameter(2)); RmsErrVec_Comb.append(BestFitComb.GetParError(2))
        
        # Only append DR energy to be plotted


        # Uncomment to print TDC-corrected energy parameters
        #MeanVec_S.append(BestFitS_Tdc.GetParameter(1)); MeanErrVec_S.append(BestFitS_Tdc.GetParError(1)); RmsVec_S.append(BestFitS_Tdc.GetParameter(2)); RmsErrVec_S.append(BestFitS_Tdc.GetParError(2))
        #MeanVec_C.append(BestFitC_Tdc.GetParameter(1)); MeanErrVec_C.append(BestFitC_Tdc.GetParError(1)); RmsVec_C.append(BestFitC_Tdc.GetParameter(2)); RmsErrVec_C.append(BestFitC_Tdc.GetParError(2))

        #MeanVec_S.append(HistScorrected_Tdc.GetMean()); MeanErrVec_S.append(HistScorrected_Tdc.GetMean()/np.sqrt(2*HistScorrected_Tdc.GetEntries())); RmsVec_S.append(HistScorrected_Tdc.GetRMS()); RmsErrVec_S.append(HistScorrected_Tdc.GetRMS()/np.sqrt(2*HistScorrected_Tdc.GetEntries()))
        #MeanVec_C.append(HistCcorrected_Tdc.GetMean()); MeanErrVec_C.append(HistCcorrected_Tdc.GetMean()/np.sqrt(2*HistCcorrected_Tdc.GetEntries())); RmsVec_C.append(HistCcorrected_Tdc.GetRMS()); RmsErrVec_C.append(HistCcorrected_Tdc.GetRMS()/np.sqrt(2*HistCcorrected_Tdc.GetEntries()))        
        # print energy parameters with DR energy built after individual correction of the S, C channels 
        #MeanVec_Comb.append(BestFitCombTdc2.GetParameter(1)); MeanErrVec_Comb.append(BestFitCombTdc2.GetParError(1)); RmsVec_Comb.append(BestFitCombTdc2.GetParameter(2)); RmsErrVec_Comb.append(BestFitCombTdc2.GetParError(2))

        



        '''
        # Show effect of correction
        ROOT.gStyle.SetOptStat(0)
        ROOT.gStyle.SetOptFit(0)
        cEnergyPlot = ROOT.TCanvas("cEnePlot{0}".format(energy), "cEnePlot{0}".format(energy), 1400, 1200)
        cEnergyPlot.cd()
        cEnergyPlot.SetLeftMargin(0.12)
        integral = HistComb.Integral()
        scale_factor = 1/integral
        HistComb.Scale(scale_factor)
        integral = HistCombCorrected.Integral()
        scale_factor = 1/integral
        HistCombCorrected.Scale(scale_factor)
        integral = HistCombCorrected_tdc.Integral()
        scale_factor = 1/integral
        HistCombCorrected_tdc.Scale(scale_factor)
        # Get Maximum
        maximum = max(HistComb.GetMaximum(), HistCombCorrected.GetMaximum(), HistCombCorrected_tdc.GetMaximum())

        # Plot raw DR energy
        HistComb.SetLineColor(ROOT.kBlue+1); HistComb.SetLineWidth(2)
        HistComb.SetLineWidth(2)     
        HistComb.SetMaximum(maximum*1.2)
        HistComb.SetTitle(r"Reco Energy ({0} GeV)".format(energy))     
        HistComb.GetYaxis().SetTitle("Normalised Counts")     
        HistComb.Draw("hist")
        # Plot DR energy / average containment
        HistCombCorrected.SetLineColor(ROOT.kRed+1); HistCombCorrected.SetLineWidth(2)
        HistCombCorrected.GetYaxis().SetTitle("Normalised Counts")     
        HistCombCorrected.SetLineWidth(2)
        HistCombCorrected.Draw("same hist")

        # Plot DR energy / average containment, with tdc correction -> attenuation
        HistCombCorrected_tdc.SetLineColor(ROOT.kBlack)
        HistCombCorrected_tdc.SetLineWidth(2)
        HistCombCorrected_tdc.GetYaxis().SetTitle("Normalised Counts")     
        HistCombCorrected_tdc.Draw("same hist")

        leg = ROOT.TLegend(0.53, 0.75, 0.97, 0.92)
        leg.SetTextSize(0.018)   
        leg.AddEntry(HistCombCorrected, r"(S-#chi C)/(1-#chi)/avg_cont")
        leg.AddEntry(HistCombCorrected_tdc, r"(S-#chi C)/(1-#chi)/avg_cont (Corrected for Timing)")
        leg.Draw() 
        cEnergyPlot.SaveAs("EnergyComparison_{0}GeV.png".format(energy))
        ROOT.gStyle.SetOptStat(1)
        ROOT.gStyle.SetOptFit(1)'''






    #DrawEnergyHist(dfCorrected_array, energies, binning_S, binning_C, "energyS", "energyC")

    # Get Noise value and make it an array
    noiseSvec = np.full(len(RmsVec_S), noiseS)
    RmsVec_S_corrected = np.sqrt(np.asarray(RmsVec_S)**2 - noiseSvec**2)
    print("S resolution before noise subtraction: ", RmsVec_S)
    print("S resolution after noise subtraction: ", RmsVec_S_corrected)

    noiseCvec = np.full(len(RmsVec_C), noiseC)
    RmsVec_C_corrected = np.sqrt(np.asarray(RmsVec_C)**2 - noiseCvec**2)
    print("C resolution before noise subtraction: ", RmsVec_C)
    print("C resolution after noise subtraction: ", RmsVec_C_corrected)

    # take pedestal S+C/2 and subtract it from combined energy
    noiseCombVec = np.full(len(RmsErrVec_C), (noiseS+noiseC)/2)
    RmsVec_Comb_corrected = np.sqrt(np.asarray(RmsVec_Comb)**2 - noiseCombVec**2)
    print("Combined resolution before noise subtraction: ", RmsVec_Comb)
    print("Combined resolution after noise subtraction: ", RmsVec_Comb_corrected)

    ##############################################################
    # Store to file energy parameters        
    df = pd.DataFrame({
        "Energy" : energies,
        "Mean_S" : MeanVec_S,
        "RMS_S" : RmsVec_S,  
        "MeanErr_S" : MeanErrVec_S,  
        "RMSErr_S" : RmsErrVec_S,      
        "Mean_C" : MeanVec_C,     
        "RMS_C" : RmsVec_C,  
        "MeanErr_C" : MeanErrVec_C,  
        "RMSErr_C" : RmsErrVec_C,  
        "Mean_Comb" : MeanVec_Comb,
        "RMS_Comb" :  RmsVec_Comb,
        "MeanErr_Comb" : MeanErrVec_Comb,
        "RMSErr_Comb" : RmsErrVec_Comb
    })
    
    df.to_csv("DRcaloData.csv", index=False, sep="\t")


    #################################################################
    # Plot responses for checks            
    sciene_mean = np.array(sciene_mean).astype(float); sciene_rms = np.array(sciene_rms).astype(float)
    cerene_mean = np.array(cerene_mean).astype(float); cerene_rms = np.array(cerene_rms).astype(float)
    drene_mean = np.array(drene_mean).astype(float); drene_rms = np.array(drene_rms).astype(float)
    energies = np.array(energies).astype(float)
    print(energies)
    print(sciene_mean)
    print(cerene_mean)
    print(drene_mean)

    print(energies)
    print(z_mean)
    print(z_mean_err)
    z_mean = np.array(z_mean).astype(float)
    z_mean_err = np.array(z_mean_err).astype(float)
    ROOT.gStyle.SetOptStat(0)
    ROOT.gStyle.SetOptFit(0)
    c = ROOT.TCanvas("c", "c", 600, 600)
    c.SetLeftMargin(0.15); c.SetRightMargin(0.05)
    graph_z = ROOT.TGraphErrors(len(energies), energies, z_mean, 0, z_mean_err)
    graph_z.SetTitle("Shower depth over energy")
    graph_z.GetXaxis().SetTitle("Energy [GeV]")
    graph_z.GetYaxis().SetTitle("Depth of CoG [mm]")
    graph_z.SetLineColor(ROOT.kViolet+8); graph_z.SetMarkerStyle(20); graph_z.SetMarkerColor(ROOT.kViolet+8)
    # choose a safe fit range with x > 0
    xmin, xmax = 5.0, 150.0
    f = ROOT.TF1("logfit", "[0] + [1]*log(x)", xmin, xmax)  # log = ln
    f.SetParameters(0.0, 1.0)  # (optional) initial guesses
    # Fit (R=respect range, Q=quiet, 0=don't draw automatically)
    graph_z.Fit(f, "R")     # or "R" to see fit printout
    f.SetLineColor(ROOT.kMagenta+1)        
    graph_z.Draw()
    f.Draw("same")
    c.SaveAs("GraphZcoordOverE.pdf")


    diff_S = (sciene_mean-energies)/energies;
    diff_S_err = sciene_rms/energies
    diff_C = (cerene_mean-energies)/energies;
    diff_C_err = cerene_rms/energies
    diff_DR = (drene_mean-energies)/energies;
    diff_DR_err = drene_rms/energies
    
    # ensure all arrays are float64 and contiguous
    x      = np.ascontiguousarray(energies,   dtype=np.float64)
    yC     = np.ascontiguousarray(diff_C,     dtype=np.float64)
    yCerr  = np.ascontiguousarray(diff_C_err, dtype=np.float64)
    yS     = np.ascontiguousarray(diff_S,     dtype=np.float64)
    ySerr  = np.ascontiguousarray(diff_S_err, dtype=np.float64)
    yDR    = np.ascontiguousarray(diff_DR,    dtype=np.float64)
    yDRerr = np.ascontiguousarray(diff_DR_err,dtype=np.float64)

    ex = np.zeros_like(x)  # <— real array, not None or 0

    # build graphs
    graphC  = ROOT.TGraphErrors(x.size, x, yC,  ex, yCerr); graphC.SetLineColor(ROOT.kBlue); graphC.SetMarkerStyle(20); graphC.SetMarkerColor(ROOT.kBlue); graphC.SetMarkerSize(1.3) 
    graphS  = ROOT.TGraphErrors(x.size, x, yS,  ex, ySerr); graphS.SetLineColor(ROOT.kRed); graphS.SetMarkerStyle(22); graphS.SetMarkerColor(ROOT.kRed); graphS.SetMarkerSize(1.3)
    graphDR = ROOT.TGraphErrors(x.size, x, yDR, ex, yDRerr); graphDR.SetLineColor(ROOT.kGreen+1); graphDR.SetMarkerStyle(29); graphDR.SetMarkerColor(ROOT.kGreen+1); graphDR.SetMarkerSize(1.3)



    #graphC = ROOT.TGraphErrors(len(energies), energies, diff_C, 0, diff_C_err)
    #graphS = ROOT.TGraphErrors(len(energies), energies, diff_S, 0, diff_S_err)
    #graphDR = ROOT.TGraphErrors(len(energies), energies, diff_DR, 0, diff_DR_err)

    c2=ROOT.TCanvas("c2" , "c2" , 700, 600)
    c2.SetFillColor(0);
    c2.SetBorderMode(0);
    c2.SetBorderSize(2);
    #c2.SetLogy();
    c2.SetTickx(1);
    c2.SetTicky(1);
    c2.SetLeftMargin(0.14);
    c2.SetRightMargin(0.05);
    c2.SetTopMargin(0.09);
    c2.SetBottomMargin(0.09);
    c2.SetFrameBorderMode(0);
    c2.SetFrameBorderMode(0);

    #diff=(peak_DRcomb-data_energy)/data_energy
    #diff_err=peak_DRcomb_error/data_energy
    linearity_graph=ROOT.TMultiGraph()
    #graph2=TGraphErrors(len(energies), energies, diff, 0, diff_err )
    #graph2.SetMarkerStyle(5)
    #graph2.SetMarkerColor(4)
    #graph2.SetLineColor(4)
    #graph2.SetMinimum(-0.001)
    #graph2.SetMaximum(0.001)
    #linearity_graph.SetTitle(r"Linearity (#pi^{+}); Energy [GeV]; (E_{meas}-E_{beam})/E_{beam}")
    linearity_graph.SetTitle(r"Response to charged pions; Energy [GeV]; (E_{meas}-E_{beam})/E_{beam}")

    linearity_graph.Add(graphC, "AP  same")
    linearity_graph.Add(graphS, "AP  same")
    linearity_graph.Add(graphDR, "AP  same")

    #linearity_graph.SetMinimum(-0.06)
    linearity_graph.SetMinimum(-0.5)

    #linearity_graph.SetMaximum(.06)
    linearity_graph.SetMaximum(0.3)

    linearity_graph.Draw("AP same")

    line1=ROOT.TLine(linearity_graph.GetXaxis().GetXmin(), 0.01, linearity_graph.GetXaxis().GetXmax(), 0.01)
    line2=ROOT.TLine(linearity_graph.GetXaxis().GetXmin(), -0.01, linearity_graph.GetXaxis().GetXmax(), -0.01)
    line3=ROOT.TLine(linearity_graph.GetXaxis().GetXmin(), 0., linearity_graph.GetXaxis().GetXmax(), 0.)
    line1.SetLineStyle(2)
    line2.SetLineStyle(2)
    line3.SetLineStyle(2)
    line3.SetLineColor(ROOT.kGreen+3)

    line1.Draw("same")
    line2.Draw("same")
    line3.Draw("same")

    alignLeft = 0.18
    alignTop = 0.83
    alignRight = 0.925
    tex0 = ROOT.TLatex(alignLeft, alignTop, "TB24 DRAGO")
    tex0.SetNDC()
    tex0.SetTextFont(72);
    tex0.SetTextSize(0.042);
    tex0.SetLineWidth(2);
    tex0.Draw("same");	
    #tex1 = ROOT.TLatex(alignLeft+0.16,alignTop,"DRAGO");
    #tex1.SetNDC();
    #tex1.SetTextFont(42);
    #tex1.SetTextSize(0.042);
    #tex1.SetLineWidth(2);
    #tex1.Draw("same");	

    tex2 = ROOT.TLatex(alignRight-0.05,alignTop+0.01,"Dual-readout corrected for containment");
    tex2.SetNDC();
    tex2.SetTextFont(42);
    tex2.SetTextSize(0.03);	tex2.SetTextAlign(32);
    tex2.SetLineWidth(2);
    tex2.Draw("same");	


    legend=ROOT.TLegend(alignLeft-0.03, alignTop-0.12, alignLeft+0.2, alignTop-0.02)
    legend.SetBorderSize(0)
    legend.SetTextSize(.035)
    legend.SetTextFont(42)
    #legend.SetHeader("HidraSim, 7m Attenuation Length")
    #legend.AddEntry(graphC, "#chi={fChi:.3f}, Geometry: {fMod} modules".format(fChi=chi, fMod=nMod), "ep")
    legend.AddEntry(graphS, "S channel", "ep")
    legend.AddEntry(graphC, "C channel", "ep")
    legend.AddEntry(graphDR, "Dual-readout, #chi={0}".format(chi_value), "ep")

    legend.Draw("same")
   
    min_S = min( (sciene_mean - energies)/energies )
    max_S = max( (sciene_mean - energies)/energies )
    min_C = min( (cerene_mean - energies)/energies )
    max_C = max( (cerene_mean - energies)/energies )
    min_DR = min( (drene_mean - energies)/energies )
    max_DR = max( (drene_mean - energies)/energies )
    xmin = linearity_graph.GetXaxis().GetXmin()
    xmax = linearity_graph.GetXaxis().GetXmax()
    # Create and draw DR TBox
    boxDR = ROOT.TBox(xmin, min_DR, xmax, max_DR)
    boxDR.SetFillColorAlpha(ROOT.kGreen, 0.1)  # Semi-transparent blue
    boxDR.SetLineColor(ROOT.kGreen)
    boxDR.Draw("same")
    print("\nMin: ", min_DR, "\tmax: ", max_DR)
    # Create and draw Sci TBox
    boxS = ROOT.TBox(xmin, min_S, xmax, max_S)
    boxS.SetFillColorAlpha(ROOT.kRed, 0.1)  # Semi-transparent blue
    boxS.SetLineColor(ROOT.kRed)
    boxS.Draw("same")
    print("\nMin: ", min_S, "\tmax: ", max_S)
    # Create and draw Cer TBox
    boxC = ROOT.TBox(xmin, min_C, xmax, max_C)
    boxC.SetFillColorAlpha(ROOT.kBlue, 0.1)  # Semi-transparent blue
    boxC.SetLineColor(ROOT.kBlue)
    boxC.Draw("same")
    print("\nMin: ", min_C, "\tmax: ", max_C)




    c2.SaveAs("ResponsePion_DRAGO.pdf")










if __name__ == "__main__":
    main()
