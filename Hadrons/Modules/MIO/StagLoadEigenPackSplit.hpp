/*
 * StagLoadEigenPackSplit.hpp, part of Hadrons (https://github.com/aportelli/Hadrons)
 *
 * Copyright (C) 2015 - 2026
 *
 * Hadrons is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 2 of the License, or
 * (at your option) any later version.
 *
 * Hadrons is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with Hadrons.  If not, see <http://www.gnu.org/licenses/>.
 *
 * See the full license in the file "LICENSE" in the top level distribution
 * directory.
 */

/*  END LEGAL */
#ifndef Hadrons_MIO_StagLoadEigenPackSplit_hpp_
#define Hadrons_MIO_StagLoadEigenPackSplit_hpp_

#include <Hadrons/Global.hpp>
#include <Hadrons/Module.hpp>
#include <Hadrons/ModuleFactory.hpp>
#include <Hadrons/EigenPack.hpp>

BEGIN_HADRONS_NAMESPACE

/******************************************************************************
 *  Staggered eigenpack loader with split-grid reading.                       *
 *                                                                            *
 *  Same parameters and result as MIO::StagLoadFermionEigenPack(Io32), plus   *
 *  ioSplit, the MPI layout of one read partition (e.g. "2 4 1 1"; empty =   *
 *  off, then it reads exactly like the original module).                    *
 *                                                                            *
 *  With ioSplit the ranks form P = (ranks)/(ranks per partition) groups.    *
 *  Each group reads a DIFFERENT eigenvector file at the same time into one  *
 *  field on its split grid; Grid_unsplit then moves the batch of P vectors  *
 *  into their full-grid slots. Reading one file has a fixed cost that does  *
 *  not shrink with more readers, so P files at once raise the total rate    *
 *  (idea from A2AVectorsIo::readBlock in J. Hildebrand's Hadrons branch     *
 *  feature/emf-gpu-offload). For Io32 the file is read in single precision *
 *  on the split grid, unsplit in single precision, then converted to double *
 *  on the full grid. Eigenvalues are collected with one global sum.         *
 *                                                                            *
 *  Needs multiFile = true (one file per vector) and Ls = 1. Each partition  *
 *  holds one split field and every rank a batch of P full-grid I/O fields   *
 *  (single precision for Io32) as temporary memory.                         *
 *                                                                            *
 *  checkVectors = n > 0 re-reads n vectors (spread over the pack, first     *
 *  and last included) the ordinary full-grid way and compares them and     *
 *  their eigenvalues with the split read; any difference is an error.      *
 *  Leave it 0 (or absent) in production.                                    *
 *                                                                            *
 *  Timers: "read" (file reads, slowest partition), "barrier", "unsplit",    *
 *  "convert". Per batch the slowest/fastest read is logged.                  *
 ******************************************************************************/
BEGIN_MODULE_NAMESPACE(MIO)

class StagLoadEigenPackSplitPar: Serializable
{
public:
    GRID_SERIALIZABLE_CLASS_MEMBERS(StagLoadEigenPackSplitPar,
                                    std::string, filestem,
                                    bool, multiFile,
                                    bool, redBlack,
                                    unsigned int, size,
                                    unsigned int, Ls,
                                    std::string, gaugeXform,
                                    std::string, action,
                                    double, mass,
                                    std::string, ioSplit,
                                    unsigned int, checkVectors);
};

template <typename Pack, typename GImpl, typename FImpl>
class TStagLoadEigenPackSplit: public Module<StagLoadEigenPackSplitPar>
{
public:
    typedef FermionOperator<FImpl> FMat;
    typedef typename Pack::Field   Field;
    typedef typename Pack::FieldIo FieldIo;
    typedef BaseEigenPack<Field>   BasePack;

public:
    GAUGE_TYPE_ALIASES(GImpl, );
    typedef typename GImpl::GaugeLinkField GaugeMat;
public:
    // constructor
    TStagLoadEigenPackSplit(const std::string name);
    // destructor
    virtual ~TStagLoadEigenPackSplit(void) {};
    // dependency relation
    virtual std::vector<std::string> getInput(void);
    virtual std::vector<std::string> getOutput(void);
    // setup
    virtual void setup(void);
    // execution
    virtual void execute(void);
private:
    void splitRead(BasePack &epack, const std::string dir, const Coordinate &layout);
    void checkRead(BasePack &epack, const std::string dir);
    static std::string vecFilename(const std::string dir, const unsigned int k);
};

MODULE_REGISTER_TMP(StagLoadFermionEigenPackSplit, ARG(TStagLoadEigenPackSplit<FermionEigenPack<STAGIMPL>, GIMPL, STAGIMPL>), MIO);
#ifdef GRID_DEFAULT_PRECISION_DOUBLE
MODULE_REGISTER_TMP(StagLoadFermionEigenPackIo32Split, ARG(TStagLoadEigenPackSplit<FermionEigenPack<STAGIMPL, STAGIMPLF>, GIMPL, STAGIMPL>), MIO);
#endif

/******************************************************************************
 *                 TStagLoadEigenPackSplit implementation                     *
 ******************************************************************************/
// constructor /////////////////////////////////////////////////////////////////
template <typename Pack, typename GImpl, typename FImpl>
TStagLoadEigenPackSplit<Pack, GImpl, FImpl>::TStagLoadEigenPackSplit(const std::string name)
: Module<StagLoadEigenPackSplitPar>(name)
{}

// dependencies/products ///////////////////////////////////////////////////////
template <typename Pack, typename GImpl, typename FImpl>
std::vector<std::string> TStagLoadEigenPackSplit<Pack, GImpl, FImpl>::getInput(void)
{
    std::vector<std::string> in;

    if (!par().gaugeXform.empty())
    {
        in = {par().gaugeXform};
    }
    in.push_back(par().action);

    return in;
}

template <typename Pack, typename GImpl, typename FImpl>
std::vector<std::string> TStagLoadEigenPackSplit<Pack, GImpl, FImpl>::getOutput(void)
{
    std::vector<std::string> out = {getName()};

    return out;
}

// setup ///////////////////////////////////////////////////////////////////////
template <typename Pack, typename GImpl, typename FImpl>
void TStagLoadEigenPackSplit<Pack, GImpl, FImpl>::setup(void)
{
    GridBase  *grid, *gridIo = nullptr, *gridRb = nullptr;

    grid   = getGrid<Field>(par().Ls);
    gridRb = getGrid<Field>(par().redBlack, par().Ls);
    if (typeHash<Field>() != typeHash<FieldIo>())
    {
        gridIo = getGrid<FieldIo>(par().redBlack, par().Ls);
    }
    envCreateDerived(BasePack, Pack, getName(), par().Ls, par().size, gridRb, gridIo);
    if (!par().gaugeXform.empty())
    {
        envTmp(GaugeMat,    "tmpXform", par().Ls, grid);
        if (par().redBlack)
        {
            envTmp(GaugeMat, "tmpXformOdd", par().Ls, gridRb);
        }
    }
}

// split-grid read /////////////////////////////////////////////////////////////
template <typename Pack, typename GImpl, typename FImpl>
void TStagLoadEigenPackSplit<Pack, GImpl, FImpl>::splitRead(BasePack &epack,
                                                            const std::string dir,
                                                            const Coordinate &layout)
{
    const unsigned int size = par().size;
    // I/O grids: single precision for Io32, otherwise the vector's own grids
    // getGrid<T>(redBlack, Ls): the full (not red-black) 4d grid, as GridCartesian
    GridCartesian *full   = dynamic_cast<GridCartesian *>(getGrid<FieldIo>(false, par().Ls));
    GridBase      *fullIo = getGrid<FieldIo>(par().redBlack, par().Ls);

    if (full == nullptr)
    {
        HADRONS_ERROR(Definition, "full I/O grid is not a GridCartesian");
    }

    if (static_cast<int>(layout.size()) != static_cast<int>(full->_ndimension))
    {
        HADRONS_ERROR(Size, "ioSplit '" + par().ioSplit + "' has "
                      + std::to_string(layout.size()) + " entries, the grid has "
                      + std::to_string(full->_ndimension) + " dimensions");
    }
    for (int d = 0; d < static_cast<int>(full->_ndimension); ++d)
    {
        if ((layout[d] <= 0) or (full->ProcessorGrid()[d] % layout[d] != 0))
        {
            HADRONS_ERROR(Size, "ioSplit '" + par().ioSplit
                          + "' does not divide the MPI layout in dimension "
                          + std::to_string(d));
        }
    }

    GridCartesian                          splitFull(full->FullDimensions(),
                                                     full->_simd_layout, layout, *full);
    std::unique_ptr<GridRedBlackCartesian> splitRb;
    GridBase                               *splitGrid = &splitFull;

    if (par().redBlack)
    {
        splitRb.reset(new GridRedBlackCartesian(&splitFull));
        splitGrid = splitRb.get();
    }

    const unsigned int nPart = full->ProcessorCount()/splitFull.ProcessorCount();
    const unsigned int part  = GridSplitVectorIndex(full, &splitFull);
    const int          cb    = par().redBlack ? Odd : Even;
    std::vector<RealD>  ev(size, 0.);
    std::vector<double> t(size, 0.);
    FieldIo             split(splitGrid);
    std::vector<FieldIo> batch(nPart, fullIo);
    ScidacReader        reader;

    LOG(Message) << "Split read of " << size << " eigenvectors from '" << dir
                 << "': " << nPart << " partitions of layout " << layout
                 << " (MPI layout " << full->ProcessorGrid() << ")" << std::endl;
    for (auto &f: batch)
    {
        f.Checkerboard() = cb;
    }
    for (unsigned int b = 0; b < size; b += nPart)
    {
        const unsigned int k = b + part;

        startTimer("read");
        if (k < size)
        {
            std::string fname;
            RealD       evk = 0.;
            double      dt  = -usecond();

            fname = vecFilename(dir, k);
            reader.open(fname);
            EigenPackIo::readHeader(epack.record, reader);
            EigenPackIo::readElement<FieldIo>(split, evk, k, reader);
            reader.close();
            dt += usecond();
            if (splitFull.IsBoss())
            {
                ev[k] = evk;
                t[k]  = dt*1.0e-6;
            }
        }
        else
        {
            split = Zero();
        }
        split.Checkerboard() = cb;
        stopTimer("read");
        startTimer("barrier");
        full->Barrier();
        stopTimer("barrier");
        startTimer("unsplit");
        Grid_unsplit(batch, split);
        stopTimer("unsplit");
        startTimer("convert");
        for (unsigned int p = 0; (p < nPart) and (b + p < size); ++p)
        {
            Field &v = epack.evec[b + p];

            if constexpr (std::is_same<Field, FieldIo>::value)
            {
                v = batch[p];
            }
            else
            {
                precisionChange(v, batch[p]);
            }
            v.Checkerboard() = cb;
        }
        stopTimer("convert");
    }
    full->GlobalSumVector(ev.data(), size);
    full->GlobalSumVector(t.data(), size);
    for (unsigned int k = 0; k < size; ++k)
    {
        epack.eval[k] = ev[k];
    }

    // per-batch slowest/fastest file read (seconds), as seen by each partition's boss
    double tSlowSum = 0.;
    for (unsigned int b = 0; b < size; b += nPart)
    {
        unsigned int n    = std::min(nPart, size - b);
        double       tMax = 0., tMin = 1.0e30;

        for (unsigned int p = 0; p < n; ++p)
        {
            tMax = std::max(tMax, t[b + p]);
            tMin = std::min(tMin, t[b + p]);
        }
        tSlowSum += tMax;
        if ((b/nPart) % 50 == 0)
        {
            LOG(Message) << "Split read batch " << b/nPart << " (vectors " << b << "-"
                         << b + n - 1 << "): slowest " << tMax << " s, fastest "
                         << tMin << " s" << std::endl;
        }
    }
    LOG(Message) << "Split read: sum of slowest file reads " << tSlowSum << " s over "
                 << (size + nPart - 1)/nPart << " batches" << std::endl;
}

// file of eigenvector k (as EigenPackIo::readPack, multiFile) ////////////////
template <typename Pack, typename GImpl, typename FImpl>
std::string TStagLoadEigenPackSplit<Pack, GImpl, FImpl>::vecFilename(const std::string dir,
                                                                     const unsigned int k)
{
    if (dir.find("shuffle") != std::string::npos)
    {
        // luchang's shuffled field writer
        return dir + "/meta" + std::to_string(k) + ".txt";
    }
    else
    {
        return dir + "/v" + std::to_string(k) + ".bin";
    }
}

// compare some split-read vectors with an ordinary full-grid read /////////////
template <typename Pack, typename GImpl, typename FImpl>
void TStagLoadEigenPackSplit<Pack, GImpl, FImpl>::checkRead(BasePack &epack,
                                                            const std::string dir)
{
    const unsigned int size = par().size;
    const unsigned int n    = std::min(par().checkVectors, size);
    GridBase           *fullIo = getGrid<FieldIo>(par().redBlack, par().Ls);
    FieldIo            io(fullIo);
    Field              v(epack.evec[0].Grid()), diff(epack.evec[0].Grid());
    ScidacReader       reader;
    PackRecord         record;
    bool               fail = false;

    for (unsigned int i = 0; i < n; ++i)
    {
        unsigned int k   = (n == 1) ? 0 : (i*(size - 1))/(n - 1);
        RealD        evk = 0.;

        reader.open(vecFilename(dir, k));
        EigenPackIo::readHeader(record, reader);
        EigenPackIo::readElement<FieldIo>(io, evk, k, reader);
        reader.close();
        if constexpr (std::is_same<Field, FieldIo>::value)
        {
            v = io;
        }
        else
        {
            precisionChange(v, io);
        }
        v.Checkerboard()    = epack.evec[k].Checkerboard();
        diff                = v - epack.evec[k];
        RealD nv = norm2(v), nd = norm2(diff);
        LOG(Message) << "Split read check: vector " << k << " |v|^2 = " << nv
                     << " |split - serial|^2 = " << nd << " eval split "
                     << epack.eval[k] << " serial " << evk << std::endl;
        if ((nd != 0.) or (evk != epack.eval[k]))
        {
            fail = true;
        }
    }
    if (fail)
    {
        HADRONS_ERROR(Io, "split read differs from the ordinary read");
    }
    LOG(Message) << "Split read check: " << n << " vectors identical to the ordinary read"
                 << std::endl;
}

// execution ///////////////////////////////////////////////////////////////////
template <typename Pack, typename GImpl, typename FImpl>
void TStagLoadEigenPackSplit<Pack, GImpl, FImpl>::execute(void)
{
    auto &epack = envGetDerived(BasePack, Pack, getName());

    if (par().ioSplit.empty())
    {
        epack.read(par().filestem, par().multiFile, vm().getTrajectory());
    }
    else
    {
        if (!par().multiFile)
        {
            HADRONS_ERROR(Argument, "ioSplit needs multiFile = true (one file per eigenvector)");
        }
        if (par().Ls != 1)
        {
            HADRONS_ERROR(Argument, "ioSplit is implemented for Ls = 1 only");
        }
        int         traj = vm().getTrajectory();
        std::string dir  = par().filestem + ((traj < 0) ? "" : ("." + std::to_string(traj)));

        startTimer("split read");
        splitRead(epack, dir, strToVec<int>(par().ioSplit));
        stopTimer("split read");
        if (par().checkVectors > 0)
        {
            startTimer("check");
            checkRead(epack, dir);
            stopTimer("check");
        }
    }
    epack.eval.resize(par().size);
    for (unsigned int i = 0; i < par().size; i++)
    {
        epack.evec[i].Checkerboard() = Odd;
    }

    if (!par().gaugeXform.empty())
    {
        LOG(Message) << "Applying gauge transformation to eigenvectors " << getName()
                     << " using " << par().gaugeXform << std::endl;
        auto &xform = envGet(GaugeMat, par().gaugeXform);
        envGetTmp(GaugeMat,    tmpXform);
        envGetTmp(GaugeMat, tmpXformOdd);

        if (par().Ls > 1)
        {
            LOG(Message) << "Creating 5d GaugeMat from " << par().gaugeXform << std::endl;
            startTimer("5-d gauge transform creation");
            for (unsigned int j = 0; j < par().Ls; j++)
            {
                InsertSlice(xform, tmpXform, j, 0);
            }
            stopTimer("5-d gauge transform creation");
        }

        pickCheckerboard(Odd, tmpXformOdd, tmpXform);
        startTimer("Transform application");
        for (unsigned int i = 0; i < par().size; i++)
        {
            LOG(Message) << "Applying gauge transformation to eigenvector i = " << i << "/" << par().size << std::endl;
            epack.evec[i].Checkerboard() = Odd;
            epack.evec[i] = tmpXformOdd * epack.evec[i];
        }
        stopTimer("Transform application");
    }
#ifdef USE_QLATTICE
    if(par().filestem.find("shuffle")!=std::string::npos){
        qlat::clear_shuffled_fields_reader_cache();
    }
#endif
}

END_MODULE_NAMESPACE

END_HADRONS_NAMESPACE

#endif // Hadrons_MIO_StagLoadEigenPackSplit_hpp_
