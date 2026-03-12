/**
 * Complex Test File for OCEP (Object Communication Error Predictor)
 * This file contains various OOP patterns to test the analyzer's 
 * detection of DIT, CBO, and Constructor Side-Effects.
 */

class Logger {
public:
    virtual void log(const char* msg) {}
};

class Base {
protected:
    Logger* logger;
public:
    Base(Logger* l) : logger(l) {
        // Safe initialization
    }
};

class Intermediate : public Base {
public:
    Intermediate(Logger* l) : Base(l) {
        // Potential Risk: Accessing virtual method of a member in constructor
        if (logger) logger->log("Intermediate Init");
    }
    virtual void setup() {}
};

class Advanced : public Intermediate {
public:
    Advanced(Logger* l) : Intermediate(l) {
        setup(); // CRITICAL: Virtual call in constructor (Patentable Feature 1)
    }
    void setup() override {}
};

class FinalProcessor : public Advanced {
public:
    FinalProcessor(Logger* l) : Advanced(l) {
        // High DIT (Depth of Inheritance)
    }
};

class HighCoupling {
    Base* b;
    Intermediate* i;
    Advanced* a;
    Logger* l;
public:
    HighCoupling(Base* _b, Intermediate* _i, Advanced* _a, Logger* _l) 
        : b(_b), i(_i), a(_a), l(_l) {
        // High CBO (Coupling Between Objects)
    }
};

class LowCohesion {
    int a, b, c, d, e;
public:
    LowCohesion() : a(0), b(0), c(0), d(0), e(0) {}
    void setA(int val) { a = val; }
    void setB(int val) { b = val; }
    void setC(int val) { c = val; }
    // Methods don't share many variables = Low Cohesion (High LCOM)
};
