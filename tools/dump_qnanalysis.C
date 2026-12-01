// Dump all correlations of a QnAnalysis output file (DataContainer<StatCollect>) to CSV,
// so that they can be compared with qnpy (tools/compare_qnanalysis.py).
//
//   source <QnAnalysis install>/bin/QnAnalysisConfig.sh
//   root -l -b -q 'dump_qnanalysis.C+("correloutput.root", "old_correlations.csv")'
//
// CSV columns: folder,key,bins(axis:lo:hi;...),mean,err_boot,err_prop,sumw
#include <QnTools/DataContainer.hpp>
#include <QnTools/StatCalculate.hpp>
#include <QnTools/StatCollect.hpp>
#include <TFile.h>
#include <TKey.h>

#include <fstream>
#include <string>
#include <vector>

void walk(TDirectory* d, const std::string& path, std::ofstream& out) {
  TIter next(d->GetListOfKeys());
  while (auto* k = (TKey*) next()) {
    std::string name = k->GetName(), cls = k->GetClassName();
    if (cls == "TDirectoryFile") {
      walk(d->GetDirectory(name.c_str()), path + "/" + name, out);
      continue;
    }
    if (cls.find("DataContainer") == std::string::npos) continue;
    auto* dc = (Qn::DataContainer<Qn::StatCollect, Qn::Axis<double>>*) k->ReadObj();
    Qn::DataContainer<Qn::StatCalculate, Qn::Axis<double>> calc(*dc);
    const auto& axes = calc.GetAxes();
    std::vector<size_t> idx;
    for (size_t i = 0; i < calc.size(); ++i) {
      calc.GetIndex(idx, i);
      std::string bins;
      for (size_t a = 0; a < axes.size(); ++a)
        bins += Form("%s%s:%g:%g", a ? ";" : "", axes[a].Name().c_str(), axes[a].GetLowerBinEdge(idx[a]),
                     axes[a].GetUpperBinEdge(idx[a]));
      const auto& s = calc.At(i);
      out << path << "," << name << "," << bins << "," << s.Mean() << "," << s.StdDevOfMeanFromBootstrapVariance()
          << "," << s.StdDevOfMeanFromPropagation() << "," << s.SumWeights() << "\n";
    }
    delete dc;
  }
}

void dump_qnanalysis(const char* in = "correloutput.root", const char* outname = "old_correlations.csv") {
  std::ofstream out(outname);
  out << "folder,key,bins,mean,err_boot,err_prop,sumw\n";
  TFile f(in);
  walk(&f, "", out);
}
