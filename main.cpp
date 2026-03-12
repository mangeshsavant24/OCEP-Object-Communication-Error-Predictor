#include "MetricExtractor.hpp"
#include <iostream>
#include <vector>
#include <string>

void printJson(const std::vector<ClassMetrics>& results) {
    std::cout << "[" << std::endl;
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& m = results[i];
        std::cout << "  {" << std::endl;
        std::cout << "    \"className\": \"" << m.className << "\"," << std::endl;
        std::cout << "    \"DIT\": " << m.DIT << "," << std::endl;
        std::cout << "    \"NOC\": " << m.NOC << "," << std::endl;
        std::cout << "    \"CBO\": " << m.CBO << "," << std::endl;
        std::cout << "    \"RFC\": " << m.RFC << "," << std::endl;
        std::cout << "    \"WMC\": " << m.WMC << "," << std::endl;
        std::cout << "    \"LCOM4\": " << m.LCOM4 << "," << std::endl;
        std::cout << "    \"hasConstructorSideEffect\": " << (m.hasConstructorSideEffect ? "true" : "false") << "," << std::endl;
        std::cout << "    \"riskScore\": " << (m.DIT * 2 + m.CBO * 5 + (m.hasConstructorSideEffect ? 50 : 0)) << std::endl;
        std::cout << "  }" << (i == results.size() - 1 ? "" : ",") << std::endl;
    }
    std::cout << "]" << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "{\"error\": \"Missing source file argument\"}" << std::endl;
        return 1;
    }

    MetricExtractor extractor;
    std::vector<ClassMetrics> results = extractor.extractMetrics(argv[1]);

    // Save to CSV for the ML pipeline
    extractor.saveToCSV(results, "metrics.csv");

    printJson(results);

    return 0;
}
