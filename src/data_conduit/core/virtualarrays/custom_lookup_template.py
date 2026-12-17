'''Custom xarray DataArray accessor for lookup operations with auto-construction of lookup arrays.'''
################################################################################
# Imports
################################################################################
import xarray as xr

from data_conduit.core.virtualarrays.base_queries import ulookup
from data_conduit.core.virtualarrays.virtual_arrays_core import construct_lookup_array

################################################################################





################################################################################
# Lookup Accessor with Auto-Construction of Lookup Array
################################################################################

@xr.register_dataarray_accessor('ulookup')
class LookupAccessorConstructor:
    '''Base class for constructing custom xarray DataArray accessors for lookup operations with auto-construction of lookup arrays.'''

    def __init__(self,
                 data_array: xr.DataArray,
                 ):
        '''Initialise the accessor with the given DataArray and construct the lookup array if not already present.'''

        self._da = data_array

        self.lookup_constructor(
            lookup_array=None,
            global_coord_name=None,
            dict_of=None,
            verbose=False,
        )

    def lookup_constructor(self,
                           lookup_array: xr.DataArray | None = None,
                           global_coord_name: str | None = 'global_coord',
                           dict_of: str | None = 'dicts',
                           verbose: bool = False,
                           ) -> xr.DataArray:
        '''Construct or validate the lookup DataArray for the accessor.'''

        # === 1| Use Provided or Pre-Attached Lookup Array =====================
        if lookup_array is not None:                                                # Use explicitly supplied lookup array
            self.lookup_array = lookup_array
            if verbose:
                print('Using provided lookup_array for accessor.')
            return lookup_array
        
        # Check for pre-attached lookup array (set by MultiSource), which allows sharing lookup arrays across multiple DataArrays without redundant construction.
        # Does not require lookup_array to be passed in constructor, allowing simple accessor usage like da.ulookup.sel(...) while still benefiting from lookup array construction 
        # and reuse when used within a MultiSource context.

        if '_lookup_array_ref' in self._da.attrs:
            self.lookup_array = self._da.attrs['_lookup_array_ref']
            if verbose:
                print('Using pre-attached lookup array from MultiSource.')
            return self.lookup_array

        # === 2| Validate dict_of Format =======================================
        if dict_of is None:
            if verbose:
                print('No dict_of provided, defaulting to "dicts" for lookup construction.')
            dict_of = 'dicts'
        else:
            dict_of = dict_of.lower()                                               # Normalise before validation and branching
            if dict_of not in ('dicts', 'tuples'):
                raise ValueError(f"dict_of must be either 'dicts' or 'tuples', got: {dict_of}")

        # === 3| Build Lookup Array From DataArray Coordinates =================
        if not hasattr(self, 'lookup_array'):

            if verbose:
                print('Lookup array not found, constructing new lookup array from DataArray coordinates.')

            # === 3a| Resolve Global Coordinate Name ===========================
            # Name of global coordinate dimension in the lookup array.
            # Assumed to be second dimension in the data array, or first dimension not including 'Time' dimension.
            if global_coord_name is None:
                non_time_dims = [dim for dim in self._da.dims if not (isinstance(dim, str) and dim.lower() == 'time')]
                if not non_time_dims:
                    raise ValueError(f'Could not infer global_coord_name from DataArray dims: {self._da.dims}')
                global_coord_name = non_time_dims[0]
                if verbose:
                    print(f'No global_coord_name provided, inferred as "{global_coord_name}" from DataArray dimensions.')

            # === 3b| Extract Global Coordinate Values =========================
            # Extract list of global coordinates to include in the DataArray.
            global_coord = self._da.coords[global_coord_name]
            if not global_coord.to_index().is_unique:
                raise ValueError(f'Global coordinate {global_coord_name!r} must contain unique labels.')
            global_values = global_coord.values.tolist()
            if verbose:
                print(f'Extracted {len(global_values)} global coordinates from DataArray from dimension "{global_coord_name}" for lookup construction.')

            # === 3c| Infer Virtual Coordinate Names ===========================
            # Names of coordinates that map each global coordinate to its virtual coordinate information.
            # Assumed to be all coordinates aligned along global_coord_name except for the global coordinate and 'Time' dimension.
            virtual_coord_names = [
                coord for coord in self._da.coords
                if coord != global_coord_name
                and not (isinstance(coord, str) and coord.lower() == 'time')
                and self._da.coords[coord].dims == (global_coord_name,)
            ]
            if verbose:
                print(f'Inferred virtual coordinate names for lookup construction: {virtual_coord_names}')

            # === 3d| Build Virtual Map ========================================
            # Dictionary mapping global coordinates to their virtual coordinate information. Can be in dict-of-dicts or dict-of-tuples format.
            # Pre-extract coordinate lists once to avoid repeated .sel() lookups.
            coord_lists = {name: self._da.coords[name].values.tolist() for name in virtual_coord_names}

            if dict_of == 'tuples':
                virtual_map = dict(zip(
                    global_values,
                    zip(*(coord_lists[name] for name in virtual_coord_names), strict=True),
                    strict=True,
                ))

            elif dict_of == 'dicts':
                virtual_map = {
                    gcoord: {vcoord: coord_lists[vcoord][idx] for vcoord in virtual_coord_names}
                    for idx, gcoord in enumerate(global_values)
                }

            if verbose:
                print(f'Constructed virtual_map with {len(virtual_map)} entries in format dict-of-{dict_of} for lookup construction.')

            # === 3e| Construct Lookup Array ===================================
            self.lookup_array, _ = construct_lookup_array(
                virtual_map=virtual_map,
                global_coord_name=global_coord_name,
                virtual_coord_names=virtual_coord_names,
                dict_of=dict_of,
                name=f'{self._da.name}_lookup_array' if self._da.name else f'{global_coord_name}_lookup_array',
                verbose=verbose,
            )
            if verbose:
                print(f'Constructed lookup_array with dimensions: {self.lookup_array.dims}, coordinates: {self.lookup_array.coords.keys()} and shape: {self.lookup_array.shape}')

        return self.lookup_array

    def __call__(self,
                 verbose: bool = False,
                 **selectors,
                 ) -> list:
        '''
        Select global coordinates based on specified criteria.
        -------------------------------
        Parameters:
            verbose: bool
                If True, function will print additional information during execution. Default is False.
            **selectors:
                Keyword arguments specifying selection criteria for virtual coordinate dimensions. 
                Keys are virtual coordinate names, values can be single values, lists, slices, or None.
        Returns:
            list:
                A list of global coordinates that match the specified selection criteria.
        
        Examples:
            da.ulookup(device='Behavior1')
            da.ulookup(device=slice('Behavior1', 'Behavior3'), localID='DIPort0')
            da.ulookup(verbose=True, device='Behavior1')
        '''
        global_coord_name = self.lookup_array.dims[0]                               # Match the lookup array's actual global dimension
        return ulookup(
            lookup_array=self.lookup_array,
            global_coord_name=global_coord_name,
            verbose=verbose,
            **selectors,
        )

    def sel(self,
            verbose: bool = False,
            **selectors,
            ) -> xr.DataArray:
        '''Alias for select().'''
        return self.select(verbose=verbose, **selectors)

    def select(self,
               verbose: bool = False,
               **selectors,
               ) -> xr.DataArray:
        '''
        Return the DataArray sliced to matching global coordinates.
        -------------------------------        
        
        Parameters:
            verbose: bool
                If True, print detailed information
            **selectors:
                Selection criteria
        
        Returns:
            xr.DataArray: DataArray sliced to matching coordinates
        
        Examples:
            da.ulookup.select(device='Behavior1')
            da.ulookup.select(device='Behavior1', localID='DIPort0')
        '''
        coords = self.__call__(verbose=verbose, **selectors)
        global_coord_name = self.lookup_array.dims[0]                               # Match the lookup array's actual global dimension
        return self._da.sel({global_coord_name: coords})

################################################################################
